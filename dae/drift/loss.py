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
    compute_drift_conditional,
    compute_drift_wta,
    compute_drift_wta_local,
    compute_drift_wta_repel,
    compute_drift_wta_soft,
)


class UnsupervisedDriftingLoss(nn.Module):
    """Drifting loss: MSE(feat_gen, stopgrad(feat_gen + V)).

    Modes:
      wta      -- hard Voronoi assignment (k-means style)
      cohesion -- kernel cohesion/separation within same-label particles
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

    def forward(
        self,
        x_gen: torch.Tensor,
        x_data: torch.Tensor,
        z_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        feat_gen = self.get_features(x_gen)

        # Precompute gen-gen distances WITH gradient for diversity loss reuse
        _WTA_MODES = {"wta", "wta_repel", "wta_soft", "wta_local"}
        need_div = self.diversity_strength > 0.0 and self.mode in _WTA_MODES
        if need_div:
            gen_dists_grad = torch.cdist(feat_gen, feat_gen)  # (G, G)

        with torch.no_grad():
            feat_data = self.get_features(x_data)
            fg = feat_gen.detach()
            norms_accum: dict = {}

            if self.mode == "base":
                V_total = torch.zeros_like(fg)
                for temp in self.temperatures:
                    V_tau, norms_tau = compute_drift(fg, feat_data, temp)
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau
                    for k, v in norms_tau.items():
                        norms_accum[k] = norms_accum.get(k, 0.0) + v

            elif self.mode == "wta":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.n_classes
                V_total = torch.zeros_like(fg)
                data_labels = None
                for temp in self.temperatures:
                    V_tau, dl, norms_tau = compute_drift_wta(
                        fg,
                        feat_data,
                        labels,
                        K,
                        temp,
                        gen_dists=gen_dists_grad.detach() if need_div else None,
                    )
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau
                    if data_labels is None:
                        data_labels = dl
                    for k, v in norms_tau.items():
                        norms_accum[k] = norms_accum.get(k, 0.0) + v

                # Compute data spread target (detached)
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "wta_repel":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.n_classes
                V_total = torch.zeros_like(fg)
                data_labels = None
                for temp in self.temperatures:
                    V_tau, dl, norms_tau = compute_drift_wta_repel(
                        fg,
                        feat_data,
                        labels,
                        K,
                        temp,
                        alpha=self.intra_repel_strength,
                        gen_dists=gen_dists_grad.detach() if need_div else None,
                    )
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau
                    if data_labels is None:
                        data_labels = dl
                    for k, v in norms_tau.items():
                        norms_accum[k] = norms_accum.get(k, 0.0) + v
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "wta_soft":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.n_classes
                V_total = torch.zeros_like(fg)
                data_labels = None
                for temp in self.temperatures:
                    V_tau, dl, norms_tau = compute_drift_wta_soft(
                        fg,
                        feat_data,
                        labels,
                        K,
                        temp,
                        assign_temp=self.assign_temp,
                    )
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau
                    if data_labels is None:
                        data_labels = dl
                    for k, v in norms_tau.items():
                        norms_accum[k] = norms_accum.get(k, 0.0) + v
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "wta_local":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.n_classes
                V_total = torch.zeros_like(fg)
                data_labels = None
                for temp in self.temperatures:
                    V_tau, dl, norms_tau = compute_drift_wta_local(
                        fg,
                        feat_data,
                        labels,
                        K,
                        temp,
                    )
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau
                    if data_labels is None:
                        data_labels = dl
                    for k, v in norms_tau.items():
                        norms_accum[k] = norms_accum.get(k, 0.0) + v
                if need_div:
                    data_spread = self._data_spread(feat_data, data_labels, K)

            elif self.mode == "cohesion":
                coh = self.cohesion_cfg
                V_total = torch.zeros_like(fg)
                for temp in self.temperatures:
                    V_tau, norms_tau = compute_drift_conditional(
                        fg,
                        feat_data,
                        z_cond,
                        temp=temp,
                        cohesion_strength=coh.cohesion_strength,
                        separation_strength=coh.separation_strength,
                    )
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau
                    for k, v in norms_tau.items():
                        norms_accum[k] = norms_accum.get(k, 0.0) + v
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
