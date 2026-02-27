"""DiT-style generator adapted for unsupervised categorical conditioning.

Key changes from original DriftDiT:
- No class labels / CFG — replaced by CategoricalEmbedder (Linear->SiLU->Linear)
- No AlphaEmbedder
- Keeps register tokens, RoPE, SwiGLU, RMSNorm, QK-Norm, adaLN-Zero
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Building blocks (self-contained, copied from drifting-model/model.py)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class RotaryPositionEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 1024, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(
        self, x: torch.Tensor, seq_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(hidden_features, out_features, bias=False)
        self.w3 = nn.Linear(in_features, hidden_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, use_qk_norm: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, rope_cos=None, rope_sin=None):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope_cos is not None:
            q, k = apply_rope(q, k, rope_cos, rope_sin)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio), dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

    def forward(self, x, c, rope_cos=None, rope_sin=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), rope_cos, rope_sin
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.linear = nn.Linear(dim, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm(x), shift, scale)
        return self.linear(x)


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


# ---------------------------------------------------------------------------
# Style embedder (per-sample stochastic conditioning, from drifting-model)
# ---------------------------------------------------------------------------


class StyleEmbedder(nn.Module):
    """Random per-sample conditioning from a learned codebook.

    Samples `num_tokens` random indices into a codebook of `codebook_size`
    learnable D-dim vectors, sums them -> (B, D).  The codebook is trained
    end-to-end; diversity comes from random sampling at both train and inference.
    """

    def __init__(self, hidden_size: int, num_tokens: int = 32, codebook_size: int = 64):
        super().__init__()
        self.num_tokens = num_tokens
        self.codebook_size = codebook_size
        self.codebook = nn.Embedding(codebook_size, hidden_size)

    def forward(self, batch_size: int, device: torch.device) -> torch.Tensor:
        idx = torch.randint(
            0, self.codebook_size, (batch_size, self.num_tokens), device=device
        )
        return self.codebook(idx).sum(dim=1)  # (B, D)


# ---------------------------------------------------------------------------
# Categorical embedder (replaces LabelEmbedder + AlphaEmbedder)
# ---------------------------------------------------------------------------


class CategoricalEmbedder(nn.Module):
    """Project concatenated one-hot categorical codes to conditioning vector."""

    def __init__(self, cond_dim: int, hidden_size: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, z_cond: torch.Tensor) -> torch.Tensor:
        return self.mlp(z_cond)


# ---------------------------------------------------------------------------
# DriftDiT for unsupervised categorical conditioning
# ---------------------------------------------------------------------------


class DriftDiT(nn.Module):
    """DiT generator: z_noise (B,C,H,W) + z_cond (B, N*K) -> image (B,C,H,W)."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        hidden_size: int = 256,
        depth: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        cond_dim: int = 20,  # N * K
        num_register_tokens: int = 8,
        use_style_embed: bool = False,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.hidden_size = hidden_size
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, hidden_size)
        # Lazy: created on first forward when noise_dim < C*H*W
        self._noise_proj: nn.Linear | None = None
        self.num_register_tokens = num_register_tokens
        self.register_tokens = nn.Parameter(
            torch.randn(1, num_register_tokens, hidden_size) * 0.02
        )

        head_dim = hidden_size // num_heads
        self.rope = RotaryPositionEmbedding(
            head_dim, max_seq_len=self.num_patches + num_register_tokens + 64
        )

        self.cond_embed = CategoricalEmbedder(cond_dim, hidden_size)
        self.use_style_embed = use_style_embed
        if use_style_embed:
            self.style_embed = StyleEmbedder(hidden_size)
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self._init_weights()

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

        self.apply(_basic_init)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.normal_(self.final_layer.linear.weight, std=0.02)
        nn.init.zeros_(self.final_layer.linear.bias)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        c, p = self.out_channels, self.patch_size
        h = w = self.img_size // p
        x = x.reshape(-1, h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(-1, c, h * p, w * p)

    def forward(self, z_noise: torch.Tensor, z_cond: torch.Tensor) -> torch.Tensor:
        B = z_noise.shape[0]
        spatial_size = self.in_channels * self.img_size * self.img_size
        if z_noise.dim() == 2 and z_noise.shape[1] < spatial_size:
            # Small latent: project to in_channels via learned linear, tile spatially
            if (
                self._noise_proj is None
                or self._noise_proj.in_features != z_noise.shape[1]
            ):
                self._noise_proj = nn.Linear(
                    z_noise.shape[1], self.in_channels, device=z_noise.device
                )
            z_noise = self._noise_proj(z_noise)  # (B, in_channels)
            z_noise = z_noise[:, :, None, None].expand(
                B, self.in_channels, self.img_size, self.img_size
            )
        elif z_noise.dim() == 2:
            z_noise = z_noise.view(B, self.in_channels, self.img_size, self.img_size)
        x = self.patch_embed(z_noise)
        register = self.register_tokens.expand(B, -1, -1)
        x = torch.cat([register, x], dim=1)
        rope_cos, rope_sin = self.rope(x, x.shape[1])
        c = self.cond_embed(z_cond)
        if self.use_style_embed:
            c = c + self.style_embed(B, z_noise.device)
        for block in self.blocks:
            x = block(x, c, rope_cos, rope_sin)
        x = x[:, self.num_register_tokens :, :]
        x = self.final_layer(x, c)
        return self.unpatchify(x)


def DriftDiT_Tiny(
    img_size=32, in_channels=3, cond_dim=20, use_style_embed=False, **kwargs
):
    return DriftDiT(
        img_size=img_size,
        patch_size=4,
        in_channels=in_channels,
        hidden_size=256,
        depth=6,
        num_heads=4,
        cond_dim=cond_dim,
        use_style_embed=use_style_embed,
        **kwargs,
    )


def DriftDiT_Small(
    img_size=32, in_channels=3, cond_dim=20, use_style_embed=False, **kwargs
):
    return DriftDiT(
        img_size=img_size,
        patch_size=4,
        in_channels=in_channels,
        hidden_size=384,
        depth=8,
        num_heads=6,
        cond_dim=cond_dim,
        use_style_embed=use_style_embed,
        **kwargs,
    )
