"""Convolutional decoders for MNIST-scale images."""

import torch
import torch.nn as nn


class ConvDecoder(nn.Module):
    """concat([noise, cond]) -> FC -> reshape -> transposed convs -> image.

    3 deconv layers: 4→8→16→32. ~800k params at hidden_dim=256.
    """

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


class _ResBlock(nn.Module):
    """Conv residual block: GroupNorm → SiLU → Conv → GroupNorm → SiLU → Conv + skip."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(min(32, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.GroupNorm(min(32, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DeepConvDecoder(nn.Module):
    """Deeper conv decoder with residual blocks.

    FC → 2×2 → [ResBlock] → 4 → [ResBlock] → 8 → [ResBlock] → 16 → [ResBlock] → 32.
    4 upsample stages + residual blocks between each. ~3-5M params at hidden_dim=512.
    """

    def __init__(
        self,
        noise_dim: int = 32,
        cond_dim: int = 2,
        hidden_dim: int = 512,
        out_channels: int = 1,
        img_size: int = 32,
    ):
        super().__init__()
        self.img_size = img_size
        init_size = img_size // 16  # 2 for 32x32
        self.init_size = init_size
        self.hidden_dim = hidden_dim

        self.fc = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, hidden_dim * init_size * init_size),
            nn.SiLU(),
        )

        ch = hidden_dim
        layers = []
        for i in range(4):  # 4 upsample stages: 2→4→8→16→32
            ch_next = ch // 2 if i < 3 else ch // 4
            layers.extend(
                [
                    _ResBlock(ch),
                    nn.ConvTranspose2d(ch, ch_next, 4, 2, 1),
                    nn.GroupNorm(min(32, ch_next), ch_next),
                    nn.SiLU(),
                ]
            )
            ch = ch_next

        layers.append(_ResBlock(ch))
        layers.append(nn.Conv2d(ch, out_channels, 1))
        layers.append(nn.Tanh())
        self.deconv = nn.Sequential(*layers)

    def forward(self, z_noise: torch.Tensor, z_cond: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_noise, z_cond], dim=-1)
        h = self.fc(z)
        h = h.view(-1, self.hidden_dim, self.init_size, self.init_size)
        return self.deconv(h)
