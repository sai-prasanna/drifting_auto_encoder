"""Convolutional decoders for MNIST-scale images."""

import torch
import torch.nn as nn


class SimpleConvDecoder(nn.Module):
    """Standard beta-TCVAE decoder: z→(1×1)→conv-only→img_size.

    Matches the architecture from Chen et al. "Isolating Sources of
    Disentanglement in VAEs" (beta-TCVAE). No FC layers — all spatial
    structure comes from transposed convolutions.

    img_size=32:
      z → reshape (C,1,1) → ConvT 512 → ConvT 64 → 64 → 32 → out (32×32)
    img_size=64:
      z → reshape (C,1,1) → ConvT 512 → ConvT 64 → 64 → 32 → 32 → out (64×64)
    """

    def __init__(
        self,
        noise_dim: int = 32,
        cond_dim: int = 2,
        hidden_dim: int = 256,  # noqa: ARG002 — kept for API compat
        out_channels: int = 1,
        img_size: int = 64,
        final_activation: str = "tanh",
        use_groupnorm: bool = False,
    ):
        super().__init__()
        assert img_size in (
            32,
            64,
        ), f"SimpleConvDecoder: img_size must be 32 or 64, got {img_size}"
        self.img_size = img_size
        _ = hidden_dim  # unused, kept for uniform build_model() interface
        in_ch = noise_dim + cond_dim
        act: nn.Module = nn.Sigmoid() if final_activation == "sigmoid" else nn.Tanh()

        def norm(ch: int) -> nn.Module:
            return (
                nn.GroupNorm(min(32, ch), ch) if use_groupnorm else nn.BatchNorm2d(ch)
            )

        layers = [
            # 1×1 → 1×1 (channel expansion)
            nn.ConvTranspose2d(in_ch, 512, 1, 1, 0),
            norm(512),
            nn.ReLU(inplace=True),
            # 1×1 → 4×4
            nn.ConvTranspose2d(512, 64, 4, 1, 0),
            norm(64),
            nn.ReLU(inplace=True),
            # 4×4 → 8×8
            nn.ConvTranspose2d(64, 64, 4, 2, 1),
            norm(64),
            nn.ReLU(inplace=True),
            # 8×8 → 16×16
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            norm(32),
            nn.ReLU(inplace=True),
        ]
        if img_size == 32:
            # 16×16 → 32×32 (final)
            layers += [nn.ConvTranspose2d(32, out_channels, 4, 2, 1), act]
        else:
            # 16×16 → 32×32 → 64×64
            layers += [
                nn.ConvTranspose2d(32, 32, 4, 2, 1),
                norm(32),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, out_channels, 4, 2, 1),
                act,
            ]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z_noise: torch.Tensor, z_cond: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_noise, z_cond], dim=-1)
        h = z.view(z.size(0), -1, 1, 1)
        return self.deconv(h)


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
        final_activation: str = "tanh",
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
        layers.append(nn.Sigmoid() if final_activation == "sigmoid" else nn.Tanh())
        self.deconv = nn.Sequential(*layers)

    def forward(self, z_noise: torch.Tensor, z_cond: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_noise, z_cond], dim=-1)
        h = self.fc(z)
        h = h.view(-1, self.hidden_dim, self.init_size, self.init_size)
        return self.deconv(h)
