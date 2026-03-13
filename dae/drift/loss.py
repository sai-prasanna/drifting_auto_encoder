"""UnsupervisedDriftingLoss: computes drift + MSE loss for training."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..conditioning import CategoricalConditioner
from ..config import CohesionConfig, DriftConfig
from .core import (
    compute_drift,
    compute_drift_cohesion_factorial,
    compute_drift_cohesion_residual,
    compute_drift_conditional,
    compute_drift_wta,
    compute_drift_wta_factorial,
    compute_drift_wta_factorial_soft,
    compute_drift_wta_local,
    compute_drift_wta_repel,
    compute_drift_wta_soft,
)


class UnsupervisedDriftingLoss(nn.Module):
    """Drifting loss: MSE(feat_gen, stopgrad(feat_gen + V)).

    All drift functions return (T, G, D) — batched over temperatures.
    normalize_each_V is applied per-temp before summing to (G, D).
    """

    def __init__(
        self,
        conditioner: CategoricalConditioner,
        drift_cfg: DriftConfig,
        cohesion_cfg: CohesionConfig,
        feature_encoder: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conditioner = conditioner
        self.mode = drift_cfg.mode
        self.temperatures = drift_cfg.temperatures
        self.normalize_each_V = drift_cfg.normalize_each_V
        self.feature_space = drift_cfg.feature_space
        self.diversity_strength = drift_cfg.diversity_strength
        self.intra_repel_strength = drift_cfg.intra_repel_strength
        self.assign_temp = drift_cfg.assign_temp
        self.cohesion_cfg = cohesion_cfg
        self.feature_encoder = feature_encoder

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.feature_encoder is not None:
            feat = self.feature_encoder(x)
        else:
            feat = x.flatten(start_dim=1)

        if self.feature_space == "l2":
            feat = F.normalize(feat, p=2, dim=1)
        return feat

    def _sum_temps(self, V_per_temp: torch.Tensor) -> torch.Tensor:
        """Optionally normalise each temperature's V, then sum to (G, D)."""
        if self.normalize_each_V:
            v_norm = torch.sqrt((V_per_temp**2).mean(dim=(1, 2), keepdim=True) + 1e-8)
            V_per_temp = V_per_temp / v_norm
        return V_per_temp.sum(dim=0)

    def forward(
        self,
        x_gen: torch.Tensor,
        x_data: torch.Tensor,
        z_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        feat_gen = self.get_features(x_gen)

        # Precompute gen-gen distances WITH gradient for diversity loss reuse
        _WTA_MODES = {
            "wta",
            "wta_repel",
            "wta_soft",
            "wta_local",
            "wta_factorial",
            "wta_factorial_soft",
        }
        need_div = self.diversity_strength > 0.0 and self.mode in _WTA_MODES
        if need_div:
            gen_dists_grad = torch.cdist(feat_gen, feat_gen)  # (G, G)

        with torch.no_grad():
            feat_data = self.get_features(x_data)
            fg = feat_gen.detach()
            temps = torch.tensor(self.temperatures, device=fg.device)

            if self.mode == "base":
                V_per_temp, norms_accum = compute_drift(fg, feat_data, temps)
                V_total = self._sum_temps(V_per_temp)

            elif self.mode == "wta":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.classes_per_factor[0]
                V_per_temp, data_labels, norms_accum = compute_drift_wta(
                    fg,
                    feat_data,
                    labels,
                    K,
                    temps,
                    gen_dists=gen_dists_grad.detach() if need_div else None,
                )
                V_total = self._sum_temps(V_per_temp)
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "wta_repel":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.classes_per_factor[0]
                V_per_temp, data_labels, norms_accum = compute_drift_wta_repel(
                    fg,
                    feat_data,
                    labels,
                    K,
                    temps,
                    alpha=self.intra_repel_strength,
                    gen_dists=gen_dists_grad.detach() if need_div else None,
                )
                V_total = self._sum_temps(V_per_temp)
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "wta_soft":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.classes_per_factor[0]
                V_per_temp, data_labels, norms_accum = compute_drift_wta_soft(
                    fg,
                    feat_data,
                    labels,
                    K,
                    temps,
                    assign_temp=self.assign_temp,
                )
                V_total = self._sum_temps(V_per_temp)
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "wta_factorial":
                labels = self.conditioner.get_labels(z_cond)  # (G, L) — all factors
                K = self.conditioner.n_classes
                V_per_temp, data_labels, norms_accum = compute_drift_wta_factorial(
                    fg, feat_data, labels, K, temps
                )
                V_total = self._sum_temps(V_per_temp)
                if need_div:
                    data_spread = self._data_spread(
                        feat_data, data_labels, K**self.conditioner.n_categoricals
                    )

            elif self.mode == "wta_factorial_soft":
                labels = self.conditioner.get_labels(z_cond)  # (G, L) — all factors
                K = self.conditioner.n_classes
                V_per_temp, data_labels, norms_accum = compute_drift_wta_factorial_soft(
                    fg, feat_data, labels, K, temps, assign_temp=self.assign_temp
                )
                V_total = self._sum_temps(V_per_temp)
                if need_div:
                    data_spread = self._data_spread(
                        feat_data, data_labels, K**self.conditioner.n_categoricals
                    )

            elif self.mode == "wta_local":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.classes_per_factor[0]
                V_per_temp, data_labels, norms_accum = compute_drift_wta_local(
                    fg,
                    feat_data,
                    labels,
                    K,
                    temps,
                )
                V_total = self._sum_temps(V_per_temp)
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "cohesion":
                coh = self.cohesion_cfg
                V_per_temp, norms_accum = compute_drift_conditional(
                    fg,
                    feat_data,
                    z_cond,
                    temps=temps,
                    cohesion_strength=coh.cohesion_strength,
                    separation_strength=coh.separation_strength,
                )
                V_total = self._sum_temps(V_per_temp)

            elif self.mode == "cohesion_factorial":
                coh = self.cohesion_cfg
                labels = self.conditioner.get_labels(z_cond)  # (G, L)
                V_per_temp, norms_accum = compute_drift_cohesion_factorial(
                    fg,
                    feat_data,
                    labels,
                    temps=temps,
                    cohesion_strength=coh.cohesion_strength,
                    separation_strength=coh.separation_strength,
                )
                V_total = self._sum_temps(V_per_temp)

            elif self.mode == "cohesion_residual":
                coh = self.cohesion_cfg
                labels = self.conditioner.get_labels(z_cond)  # (G, L)
                V_per_temp, norms_accum = compute_drift_cohesion_residual(
                    fg,
                    feat_data,
                    labels,
                    temps=temps,
                    cohesion_strength=coh.cohesion_strength,
                    separation_strength=coh.separation_strength,
                )
                V_total = self._sum_temps(V_per_temp)
            else:
                raise ValueError(f"Unknown drift mode: {self.mode!r}")

            target = (feat_gen + V_total).detach()

        loss = torch.mean((feat_gen - target) ** 2)

        info = {
            "loss": loss.item(),
            "drift_norm_mean": torch.mean(V_total**2).item() ** 0.5,
            **norms_accum,
        }

        # Expose WTA data labels for metrics (underscore = internal, not a wandb scalar)
        if self.mode in _WTA_MODES and data_labels is not None:
            info["_data_labels"] = data_labels

        # Diversity loss (outside no_grad — needs gradient through feat_gen)
        if need_div:
            loss_div = self._diversity_loss(gen_dists_grad, labels, K, data_spread)
            loss = loss + self.diversity_strength * loss_div
            info["loss_div"] = loss_div.item()

        return loss, info

    def _data_spread(
        self, feat_data: torch.Tensor, data_labels: torch.Tensor, K: int
    ) -> torch.Tensor:
        """Mean intra-class pairwise L2 distance for data (target). Shape: (K,)"""
        data_dists = torch.cdist(feat_data, feat_data)
        one_hot = F.one_hot(data_labels, K).float()
        same = one_hot @ one_hot.T
        same.fill_diagonal_(0.0)
        class_sums = torch.einsum(
            "gh, gk, hk -> k", data_dists * same, one_hot, one_hot
        )
        counts = one_hot.sum(0)
        pair_counts = counts * (counts - 1)
        return class_sums / pair_counts.clamp_min(1.0)

    def _diversity_loss(
        self,
        gen_dists: torch.Tensor,
        labels: torch.Tensor,
        K: int,
        data_spread: torch.Tensor,
    ) -> torch.Tensor:
        """Match gen intra-class spread to data spread. Returns scalar loss."""
        one_hot = F.one_hot(labels, K).float()
        same = one_hot @ one_hot.T
        same.fill_diagonal_(0.0)
        class_sums = torch.einsum("gh, gk, hk -> k", gen_dists * same, one_hot, one_hot)
        counts = one_hot.sum(0)
        pair_counts = counts * (counts - 1)
        gen_spread = class_sums / pair_counts.clamp_min(1.0)
        active = pair_counts > 1
        if not active.any():
            return gen_dists.new_tensor(0.0)
        return ((gen_spread[active] - data_spread[active]) ** 2).mean()
