"""Data sampling: protocol + factory."""

from __future__ import annotations

from typing import Protocol

import torch

from .images import ImageDataSampler
from .toy import TOY_SAMPLERS, ToyDataSampler


class DataSampler(Protocol):
    """Uniform interface for all data sources."""

    def sample(self, n: int) -> torch.Tensor: ...


def build_data_sampler(dataset: str, device: torch.device, **kwargs) -> DataSampler:
    """Factory: build a data sampler by dataset name."""
    if dataset in TOY_SAMPLERS:
        return ToyDataSampler(dataset, device=device)
    elif dataset in ("mnist", "cifar10", "dsprites"):
        return ImageDataSampler(
            dataset=dataset,
            img_size=kwargs.get("img_size", 32),
            data_root=kwargs.get("data_root", "./data"),
            device=device,
        )
    else:
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Available: {list(TOY_SAMPLERS.keys()) + ['mnist', 'cifar10', 'dsprites']}"
        )
