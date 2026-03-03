"""MetricsEvaluator: tiered evaluation (cheap/eval/FID) for training loop."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..conditioning import CategoricalConditioner
from ..config import ExperimentConfig
from ..drift.loss import UnsupervisedDriftingLoss
from .metrics import (
    chamfer_distance,
    cluster_nmi,
    compute_fid,
    compute_metrics,
    separation_score,
    silhouette_score_metric,
)


class MetricsEvaluator:
    """Owns evaluation logic and expensive state (FID metric, cached features)."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        loss_fn: UnsupervisedDriftingLoss,
        conditioner: CategoricalConditioner,
        device: torch.device,
        is_toy: bool,
    ):
        self.cfg = cfg
        self.mcfg = cfg.metrics
        self.loss_fn = loss_fn
        self.conditioner = conditioner
        self.device = device
        self.is_toy = is_toy

    def _sample_noise(self, n: int) -> torch.Tensor:
        shape = (n, self.cfg.model.noise_dim)
        if self.cfg.model.noise_dist == "uniform":
            z = torch.rand(shape, device=self.device) * 6 - 3
        else:
            z = torch.randn(shape, device=self.device)
        if self.cfg.model.noise_scale:
            scale = torch.tensor(self.cfg.model.noise_scale, device=self.device)
            z = z * scale
        return z

    def should_eval(self, step: int) -> bool:
        return self.mcfg.eval_interval > 0 and step % self.mcfg.eval_interval == 0

    def should_fid(self, step: int, total_steps: int) -> bool:
        iv = self.mcfg.fid_interval
        if iv == 0 or self.is_toy:
            return False
        if iv == -1:
            return step == total_steps - 1
        return step % iv == 0

    def compute_cheap_metrics(
        self,
        x_gen: torch.Tensor,
        x_data: torch.Tensor,
        z_cond: torch.Tensor,
        data_labels: torch.Tensor | None = None,
    ) -> dict:
        """Tier-1: usage entropy, var ratio, intra-class L2, assignment entropy."""
        return compute_metrics(
            x_gen,
            x_data,
            z_cond,
            self.conditioner.n_categoricals,
            self.conditioner.n_classes,
            data_labels=data_labels,
        )

    @torch.no_grad()
    def compute_eval_metrics(
        self,
        ema_model: nn.Module,
        data_sampler,
    ) -> dict:
        """Tier-2: separation score, optionally NMI. Uses EMA model, 4096 samples."""
        info: dict = {}
        n = 4096

        z_cond = self.conditioner.sample(n, self.device)
        z_noise = self._sample_noise(n)
        x_gen = ema_model(z_noise, z_cond)

        # Separation score + silhouette (only meaningful for K > 1)
        if self.conditioner.n_classes > 1:
            feat_gen = self.loss_fn.get_features(x_gen)
            labels = self.conditioner.get_labels(z_cond)[:, 0]
            info["separation_score"] = separation_score(feat_gen, labels)
            info["silhouette"] = silhouette_score_metric(feat_gen, labels)

        # Chamfer distance (toy only — cheap 2D point cloud metric)
        if self.is_toy:
            x_data = data_sampler.sample(n)
            info.update(chamfer_distance(x_gen, x_data))

        # NMI (requires ground-truth labels from image dataset)
        if self.mcfg.compute_nmi and hasattr(data_sampler, "sample_with_labels"):
            x_data, true_labels = data_sampler.sample_with_labels(n)
            feat_data = self.loss_fn.get_features(x_data)
            feat_gen_d = self.loss_fn.get_features(x_gen).detach()
            # Voronoi: assign data to nearest gen centroid
            K = self.conditioner.n_classes
            gen_labels = self.conditioner.get_labels(z_cond)[:, 0]
            centroids = torch.stack(
                [feat_gen_d[gen_labels == c].mean(0) for c in range(K)]
            )
            dists = torch.cdist(feat_data, centroids)
            pred_labels = dists.argmin(dim=1)
            info["nmi"] = cluster_nmi(pred_labels, true_labels)

        return info

    @torch.no_grad()
    def compute_fid_metric(
        self,
        ema_model: nn.Module,
        data_sampler,
    ) -> dict:
        """Tier-3: FID between real and generated images."""
        n = self.mcfg.fid_n_samples
        batch_size = min(512, n)

        # Collect generated images in batches
        gen_chunks = []
        remaining = n
        while remaining > 0:
            b = min(batch_size, remaining)
            z_cond = self.conditioner.sample(b, self.device)
            z_noise = self._sample_noise(b)
            gen_chunks.append(ema_model(z_noise, z_cond).cpu())
            remaining -= b
        gen_images = torch.cat(gen_chunks, dim=0)

        # Collect real images
        real_chunks = []
        remaining = n
        while remaining > 0:
            b = min(batch_size, remaining)
            real_chunks.append(data_sampler.sample(b).cpu())
            remaining -= b
        real_images = torch.cat(real_chunks, dim=0)

        fid_val = compute_fid(real_images, gen_images, self.device)
        return {"fid": fid_val}
