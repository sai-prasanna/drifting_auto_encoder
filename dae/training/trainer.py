"""Main step-based training loop."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

from ..conditioning import CategoricalConditioner
from ..config import ExperimentConfig, save_config
from ..data import DataSampler
from ..drift.loss import UnsupervisedDriftingLoss
from ..evaluation.evaluator import MetricsEvaluator
from ..evaluation.visualization import (
    visualize_image_latent_grid,
    visualize_image_latent_traversal,
    visualize_images,
    visualize_toy,
    visualize_toy_latent,
)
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

            # Derive group from output_dir basename if not set
            group = cfg.logging.wandb_group or Path(cfg.logging.output_dir).name
            name = cfg.logging.wandb_name or None
            self.wandb_run = wandb.init(
                project=cfg.logging.wandb_project,
                entity=cfg.logging.wandb_entity or None,
                group=group,
                name=name,
                config=asdict(cfg),
                dir=cfg.logging.output_dir,
            )

        self.is_toy = cfg.data.dataset not in ("mnist", "cifar10", "dsprites")
        self.is_latent_toy = self.is_toy and conditioner.n_classes == 1
        self.is_latent_image = (
            not self.is_toy and conditioner.n_classes == 1 and cfg.model.noise_dim <= 2
        )
        # Higher-dim continuous latent on images (e.g., dSprites 5D) — use traversal viz
        self.is_latent_image_hd = (
            not self.is_toy and conditioner.n_classes == 1 and cfg.model.noise_dim > 2
        )

        # Metrics evaluator
        self.evaluator = MetricsEvaluator(
            cfg, loss_fn, conditioner, device, self.is_toy
        )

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
            z_noise = self._sample_noise(cfg.training.gen_batch_size)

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

            # Pop internal tensors before logging
            data_labels = info.pop("_data_labels", None)

            # Cheap metrics (tier-1) at log_interval
            extra_console = ""
            if step % cfg.logging.log_interval == 0:
                cheap = self.evaluator.compute_cheap_metrics(
                    x_gen.detach(), x_data, z_cond, data_labels
                )
                info.update(cheap)
                if "intra_l2_mean" in cheap:
                    extra_console += f" intra_l2={cheap['intra_l2_mean']:.2f}"

            # Eval metrics (tier-2) at eval_interval
            if self.evaluator.should_eval(step):
                self.ema.shadow.eval()
                eval_info = self.evaluator.compute_eval_metrics(
                    self.ema.shadow, self.data_sampler
                )
                info.update(eval_info)
                if "separation_score" in eval_info:
                    extra_console += f" sep={eval_info['separation_score']:.1f}"
                if "silhouette" in eval_info:
                    extra_console += f" sil={eval_info['silhouette']:.3f}"
                if "nmi" in eval_info:
                    extra_console += f" nmi={eval_info['nmi']:.3f}"
                if "chamfer" in eval_info:
                    extra_console += f" chamfer={eval_info['chamfer']:.4f}"

            # FID (tier-3) at fid_interval
            if self.evaluator.should_fid(step, cfg.training.steps):
                self.ema.shadow.eval()
                fid_info = self.evaluator.compute_fid_metric(
                    self.ema.shadow, self.data_sampler
                )
                info.update(fid_info)
                if "fid" in fid_info:
                    extra_console += f" fid={fid_info['fid']:.1f}"

            # Logging
            is_log_step = step % cfg.logging.log_interval == 0
            has_extra = bool(extra_console)
            if is_log_step or has_extra:
                div_str = f" div={info['loss_div']:.4e}" if "loss_div" in info else ""
                vstr = ""
                if "vpos_rms" in info:
                    vstr = f" v+={info['vpos_rms']:.3f} v-={info['vneg_rms']:.3f}"
                    if "vcoh_rms" in info:
                        vstr += f" vcoh={info['vcoh_rms']:.3f}"
                print(
                    f"[step {step:>6d}] loss={loss_ema:.4e} drift={info['drift_norm_mean']:.3f}{vstr}{div_str}{extra_console} lr={info['lr']:.2e}"
                )
                if self.use_wandb:
                    import wandb

                    wandb_info = self._prefix_for_wandb(info)
                    wandb.log(wandb_info, step=step)

            # Visualization
            if step % cfg.logging.viz_interval == 0 or step == cfg.training.steps - 1:
                self._visualize(step)

            # Checkpoint
            if step > 0 and step % cfg.logging.save_interval == 0:
                self._save_checkpoint(step)

        # Final save
        self._save_checkpoint(cfg.training.steps)
        print("Training complete.")

    @staticmethod
    def _prefix_for_wandb(info: dict) -> dict:
        """Add panel-group prefixes to keys for wandb dashboard organization."""
        _PREFIXES = {
            "loss": "train/",
            "loss_div": "train/",
            "drift_norm_mean": "train/",
            "vpos_rms": "train/",
            "vneg_rms": "train/",
            "vcoh_rms": "train/",
            "vintra_rms": "train/",
            "lr": "train/",
            "grad_norm": "train/",
            "usage_entropy": "categories/",
            "var_ratio": "categories/",
            "intra_l2": "categories/",
            "data_assign_entropy": "categories/",
            "separation_score": "eval/",
            "silhouette": "eval/",
            "nmi": "eval/",
            "chamfer": "quality/",
            "fid": "quality/",
        }
        out = {}
        for k, v in info.items():
            prefix = ""
            for pattern, pfx in _PREFIXES.items():
                if k.startswith(pattern) or k == pattern:
                    prefix = pfx
                    break
            out[prefix + k] = v
        return out

    def _sample_noise(self, batch_size: int) -> torch.Tensor:
        shape = (batch_size, self.cfg.model.noise_dim)
        if self.cfg.model.noise_dist == "uniform":
            z = torch.rand(shape, device=self.device) * 6 - 3  # Uniform[-3, 3]
        else:
            z = torch.randn(shape, device=self.device)
        if self.cfg.model.noise_scale:
            scale = torch.tensor(self.cfg.model.noise_scale, device=self.device)
            z = z * scale
        return z

    @torch.no_grad()
    def _visualize(self, step: int):
        self.model.eval()
        cfg = self.cfg

        if self.is_latent_toy:
            fig = visualize_toy_latent(
                self.model,
                self.data_sampler,
                self.conditioner,
                cfg.model.noise_dim,
                self.device,
                step,
                noise_dist=cfg.model.noise_dist,
                noise_scale=cfg.model.noise_scale or None,
            )
        elif self.is_toy:
            fig = visualize_toy(
                self.model,
                self.data_sampler,
                self.conditioner,
                cfg.model.noise_dim,
                self.device,
                step,
            )
        elif self.is_latent_image:
            fig = visualize_image_latent_grid(
                self.model,
                self.conditioner,
                cfg.model.noise_dim,
                self.device,
                step,
                noise_scale=cfg.model.noise_scale or None,
                noise_dist=cfg.model.noise_dist,
            )
        elif self.is_latent_image_hd:
            fig = visualize_image_latent_traversal(
                self.model,
                self.conditioner,
                cfg.model.noise_dim,
                self.device,
                step,
                noise_scale=cfg.model.noise_scale or None,
            )
            # Also save random samples grid
            z_cond = self.conditioner.sample(cfg.training.gen_batch_size, self.device)
            z_noise = self._sample_noise(cfg.training.gen_batch_size)
            x_gen = self.model(z_noise, z_cond)
            fig_samples = visualize_images(
                x_gen.cpu(),
                z_cond.cpu(),
                self.conditioner,
                step,
            )
            samples_path = self.output_dir / f"samples_step{step:06d}.png"
            fig_samples.savefig(samples_path, dpi=100, bbox_inches="tight")
            if self.use_wandb:
                import wandb

                wandb.log({"random_samples": wandb.Image(str(samples_path))}, step=step)
            import matplotlib.pyplot as plt

            plt.close(fig_samples)
        else:
            z_cond = self.conditioner.sample(cfg.training.gen_batch_size, self.device)
            z_noise = self._sample_noise(cfg.training.gen_batch_size)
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
