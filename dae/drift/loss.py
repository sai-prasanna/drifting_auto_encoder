"""UnsupervisedDriftingLoss: computes drift + MSE loss for training."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..conditioning import CategoricalConditioner
from ..config import CohesionConfig, DriftConfig
from .core import compute_drift, compute_drift_conditional, compute_drift_wta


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

        with torch.no_grad():
            feat_data = self.get_features(x_data)
            fg = feat_gen.detach()

            if self.mode == "base":
                V_total = torch.zeros_like(fg)
                for temp in self.temperatures:
                    V_tau = compute_drift(fg, feat_data, temp)
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau

            elif self.mode == "wta":
                labels = self.conditioner.get_labels(z_cond)[:, 0]
                K = self.conditioner.n_classes
                V_total = torch.zeros_like(fg)
                for temp in self.temperatures:
                    V_tau = compute_drift_wta(fg, feat_data, labels, K, temp)
                    if self.normalize_each_V:
                        v_norm = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
                        V_tau = V_tau / v_norm
                    V_total = V_total + V_tau

            elif self.mode == "cohesion":
                coh = self.cohesion_cfg
                V_total = torch.zeros_like(fg)
                for temp in self.temperatures:
                    V_tau = compute_drift_conditional(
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
            else:
                raise ValueError(f"Unknown drift mode: {self.mode!r}")

            target = (feat_gen + V_total).detach()

        loss = torch.mean((feat_gen - target) ** 2)

        info = {
            "loss": loss.item(),
            "drift_norm_mean": torch.mean(V_total**2).item() ** 0.5,
        }
        return loss, info
