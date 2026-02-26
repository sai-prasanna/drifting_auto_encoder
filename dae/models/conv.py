"""Convolutional decoder for MNIST-scale images."""

import torch
import torch.nn as nn


class ConvDecoder(nn.Module):
    """concat([noise, cond]) -> FC -> reshape -> transposed convs -> image."""

    def __init__(
        self,
        noise_dim: int = 32,
        cond_dim: int = 2,
        hidden_dim: int = 256,
        out_channels: int = 1,
        img_size: int = 32,
    ):
        super().__init__()
        self.img_size = img_size
        init_size = img_size // 8  # 4 for 32x32

        self.fc = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, hidden_dim * init_size * init_size),
            nn.SiLU(),
        )
        self.init_size = init_size
        self.hidden_dim = hidden_dim

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim // 2, 4, 2, 1),  # 4->8
            nn.GroupNorm(16, hidden_dim // 2),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden_dim // 2, hidden_dim // 4, 4, 2, 1),  # 8->16
            nn.GroupNorm(8, hidden_dim // 4),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden_dim // 4, out_channels, 4, 2, 1),  # 16->32
            nn.Tanh(),
        )

    def forward(self, z_noise: torch.Tensor, z_cond: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_noise, z_cond], dim=-1)
        h = self.fc(z)
        h = h.view(-1, self.hidden_dim, self.init_size, self.init_size)
        return self.deconv(h)
