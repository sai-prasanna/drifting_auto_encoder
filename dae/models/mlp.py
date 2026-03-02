"""Conditional MLP generators."""

import torch
import torch.nn as nn


class CondMLP(nn.Module):
    """MLP conditioned on a one-hot vector: concat([noise, cond]) -> output.

    For images, set img_shape=(C, H, W) to reshape flat output to image dims.
    """

    def __init__(
        self,
        in_dim: int = 32,
        cond_dim: int = 2,
        hidden: int = 256,
        out_dim: int = 2,
        img_shape: tuple[int, ...] | None = None,
    ):
        super().__init__()
        self.img_shape = img_shape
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
        h = self.net(torch.cat([z_noise, z_cond], dim=-1))
        if self.img_shape is not None:
            h = h.view(-1, *self.img_shape)
        return h
