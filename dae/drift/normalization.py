"""Feature and drift normalization (Sec A.6 of paper).

Ported from drifting-model/drifting.py — fully self-contained.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def normalize_features(
    features: torch.Tensor,
    scale: Optional[float] = None,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """Standardize features then scale so average pairwise distance ~ sqrt(D).

    Returns:
        (normalized_features, scale, mean, std)
    """
    D = features.shape[1]
    target_dist = D**0.5

    with torch.no_grad():
        if mean is None:
            mean = features.mean(dim=0, keepdim=True)
        if std is None:
            std = features.std(dim=0, keepdim=True) + 1e-8

    features_std = (features - mean) / std

    if scale is None:
        with torch.no_grad():
            n_sample = min(features.shape[0], 256)
            idx = torch.randperm(features.shape[0], device=features.device)[:n_sample]
            subset = features_std[idx]
            dists = torch.cdist(subset, subset, p=2)
            mask = ~torch.eye(n_sample, dtype=torch.bool, device=features.device)
            avg_dist = dists[mask].mean()
            scale = (target_dist / (avg_dist + 1e-8)).item()

    return features_std * scale, scale, mean, std


def normalize_drift(
    V: torch.Tensor,
    target_variance: float = 1.0,
) -> torch.Tensor:
    """Normalize drift so E[V^2] ~ target_variance."""
    current_var = torch.mean(V**2)
    scale = (target_variance / (current_var + 1e-8)) ** 0.5
    return V * scale
