"""Model factory."""

from __future__ import annotations

import torch.nn as nn

from ..config import ExperimentConfig
from .conv import ConvDecoder, DeepConvDecoder, SimpleConvDecoder
from .dit import DriftDiT, DriftDiT_Small, DriftDiT_Tiny
from .mlp import CondMLP


def build_model(cfg: ExperimentConfig) -> nn.Module:
    """Build a generator model from config."""
    cond_dim = cfg.categorical.n_categoricals * cfg.categorical.n_classes
    arch = cfg.model.arch.lower()

    if arch == "mlp":
        return CondMLP(
            in_dim=cfg.model.noise_dim,
            cond_dim=cond_dim,
            hidden=cfg.model.hidden_dim,
            out_dim=cfg.model.out_dim,
        )
    elif arch == "mlp-image":
        img_shape = (cfg.data.in_channels, cfg.data.img_size, cfg.data.img_size)
        return CondMLP(
            in_dim=cfg.model.noise_dim,
            cond_dim=cond_dim,
            hidden=cfg.model.hidden_dim,
            out_dim=cfg.data.in_channels * cfg.data.img_size * cfg.data.img_size,
            img_shape=img_shape,
        )
    elif arch == "conv":
        return ConvDecoder(
            noise_dim=cfg.model.noise_dim,
            cond_dim=cond_dim,
            hidden_dim=cfg.model.hidden_dim,
            out_channels=cfg.data.in_channels,
            img_size=cfg.data.img_size,
        )
    elif arch == "conv-simple":
        return SimpleConvDecoder(
            noise_dim=cfg.model.noise_dim,
            cond_dim=cond_dim,
            out_channels=cfg.data.in_channels,
            img_size=cfg.data.img_size,
            final_activation=cfg.model.final_activation,
            use_groupnorm=cfg.model.use_groupnorm,
        )
    elif arch == "conv-deep":
        return DeepConvDecoder(
            noise_dim=cfg.model.noise_dim,
            cond_dim=cond_dim,
            hidden_dim=cfg.model.hidden_dim,
            out_channels=cfg.data.in_channels,
            img_size=cfg.data.img_size,
            final_activation=cfg.model.final_activation,
        )
    elif arch == "dit" or arch == "dit-tiny":
        return DriftDiT_Tiny(
            img_size=cfg.data.img_size,
            in_channels=cfg.data.in_channels,
            cond_dim=cond_dim,
            use_style_embed=cfg.model.use_style_embed,
        )
    elif arch == "dit-small":
        return DriftDiT_Small(
            img_size=cfg.data.img_size,
            in_channels=cfg.data.in_channels,
            cond_dim=cond_dim,
            use_style_embed=cfg.model.use_style_embed,
        )
    else:
        raise ValueError(
            f"Unknown architecture: {arch}  (choices: mlp, mlp-image, conv, conv-simple, conv-deep, dit, dit-tiny, dit-small)"
        )
