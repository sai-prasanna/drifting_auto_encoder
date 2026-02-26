"""Main step-based training loop."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ..conditioning import CategoricalConditioner
from ..config import ExperimentConfig, save_config
from ..data import DataSampler
from ..drift.loss import UnsupervisedDriftingLoss
from ..evaluation.visualization import visualize_images, visualize_toy
from ..utils import count_params
from .ema import EMA
from .scheduler import WarmupLRScheduler


class Trainer:
    """Step-based training loop unifying toy and image experiments."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: nn.Module,
        loss_fn: UnsupervisedDriftingLoss,
        data_sampler: DataSampler,
        conditioner: CategoricalConditioner,
        device: torch.device,
    ):
        self.cfg = cfg
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.data_sampler = data_sampler
        self.conditioner = conditioner
        self.device = device

        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
        self.ema = EMA(model, decay=cfg.training.ema_decay)
        self.scheduler = WarmupLRScheduler(
            self.optimizer, cfg.training.warmup_steps, cfg.training.lr
        )

        self.output_dir = Path(cfg.logging.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # wandb
        self.use_wandb = bool(cfg.logging.wandb_project)
        self.wandb_run = None
        if self.use_wandb:
            import wandb

            self.wandb_run = wandb.init(
                project=cfg.logging.wandb_project,
                entity=cfg.logging.wandb_entity or None,
                config=cfg.__dict__,
            )

        self.is_toy = cfg.model.arch == "mlp" and cfg.model.out_dim == 2

    def train(self):
        cfg = self.cfg
        save_config(cfg, self.output_dir / "config.yaml")

        print(f"Model params: {count_params(self.model):,}")
        print(f"Training for {cfg.training.steps} steps on {self.device}")

        loss_ema = None

        for step in range(cfg.training.steps):
            self.model.train()

            # Sample data and generate
            x_data = self.data_sampler.sample(cfg.data.batch_size)
            z_cond = self.conditioner.sample(cfg.training.gen_batch_size, self.device)
            z_noise = torch.randn(
                cfg.training.gen_batch_size, cfg.model.noise_dim, device=self.device
            )

            x_gen = self.model(z_noise, z_cond)

            # Compute loss
            loss, info = self.loss_fn(x_gen, x_data, z_cond)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()

            if cfg.training.grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg.training.grad_clip
                )
                info["grad_norm"] = grad_norm.item()

            self.optimizer.step()
            self.ema.update(self.model)
            self.scheduler.step()

            info["lr"] = self.scheduler.get_lr()
            loss_ema = (
                info["loss"]
                if loss_ema is None
                else 0.96 * loss_ema + 0.04 * info["loss"]
            )

            # Logging
            if step % cfg.logging.log_interval == 0:
                print(
                    f"[step {step:>6d}] loss={loss_ema:.4e} drift={info['drift_norm_mean']:.3f} lr={info['lr']:.2e}"
                )
                if self.use_wandb:
                    import wandb

                    wandb.log(info, step=step)

            # Visualization
            if step % cfg.logging.viz_interval == 0 or step == cfg.training.steps - 1:
                self._visualize(step)

            # Checkpoint
            if step > 0 and step % cfg.logging.save_interval == 0:
                self._save_checkpoint(step)

        # Final save
        self._save_checkpoint(cfg.training.steps)
        print("Training complete.")

    @torch.no_grad()
    def _visualize(self, step: int):
        self.model.eval()
        cfg = self.cfg

        if self.is_toy:
            fig = visualize_toy(
                self.model,
                self.data_sampler,
                self.conditioner,
                cfg.model.noise_dim,
                self.device,
                step,
            )
        else:
            z_cond = self.conditioner.sample(cfg.training.gen_batch_size, self.device)
            z_noise = torch.randn(
                cfg.training.gen_batch_size, cfg.model.noise_dim, device=self.device
            )
            x_gen = self.model(z_noise, z_cond)
            fig = visualize_images(
                x_gen.cpu(),
                z_cond.cpu(),
                self.conditioner,
                step,
            )

        path = self.output_dir / f"viz_step{step:06d}.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        if self.use_wandb:
            import wandb

            wandb.log({"samples": wandb.Image(str(path))}, step=step)
        import matplotlib.pyplot as plt

        plt.close(fig)

    def _save_checkpoint(self, step: int):
        path = self.output_dir / f"checkpoint_{step:06d}.pt"
        torch.save(
            {
                "step": step,
                "model": self.model.state_dict(),
                "ema": self.ema.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
            },
            path,
        )
        print(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: str | Path):
        """Resume from a checkpoint."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.ema.load_state_dict(ckpt["ema"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        return ckpt["step"]
