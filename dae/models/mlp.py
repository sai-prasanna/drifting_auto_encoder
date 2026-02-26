"""Conditional MLP generator for toy 2D experiments."""

import torch
import torch.nn as nn


class CondMLP(nn.Module):
    """MLP conditioned on a one-hot vector: concat([noise, cond]) -> output."""

    def __init__(
        self, in_dim: int = 32, cond_dim: int = 2, hidden: int = 256, out_dim: int = 2
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z_noise: torch.Tensor, z_cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_noise, z_cond], dim=-1))
