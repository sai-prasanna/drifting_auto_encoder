"""UnsupervisedDriftingLoss: computes drift + MSE loss for training."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..conditioning import CategoricalConditioner
from ..config import CohesionConfig, DriftConfig
from .core import compute_drift_conditional


class UnsupervisedDriftingLoss(nn.Module):
    """Drifting loss: MSE(gen, stopgrad(gen + V)).

    V is computed via compute_drift_conditional (base drift + cohesion).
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
        self.temperatures = drift_cfg.temperatures
        self.feature_space = drift_cfg.feature_space
        self.cohesion_cfg = cohesion_cfg
        self.feature_encoder = feature_encoder

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.feature_space == "pixel" or self.feature_encoder is None:
            return x.flatten(start_dim=1)
        else:
            return self.feature_encoder(x)

    def forward(
        self,
        x_gen: torch.Tensor,
        x_data: torch.Tensor,
        z_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        feat_gen = self.get_features(x_gen)

        with torch.no_grad():
            feat_data = self.get_features(x_data)

            coh = self.cohesion_cfg

            V_total = torch.zeros_like(feat_gen)
            for temp in self.temperatures:
                V_total = V_total + compute_drift_conditional(
                    feat_gen,
                    feat_data,
                    z_cond,
                    temp=temp,
                    cohesion_strength=coh.cohesion_strength,
                    separation_strength=coh.separation_strength,
                    attract_data=coh.attract_data,
                    repel_gen=coh.repel_gen,
                )

            target = (feat_gen + V_total).detach()

        loss = torch.mean((feat_gen - target) ** 2)

        info = {
            "loss": loss.item(),
            "drift_norm_mean": torch.mean(V_total**2).item() ** 0.5,
        }
        return loss, info
