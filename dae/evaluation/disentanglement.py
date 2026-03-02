"""Disentanglement metrics: DCI and MIG via generator→nearest-neighbor matching."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _match_gen_to_data(
    model: nn.Module,
    data_sampler,
    noise_dim: int,
    device: torch.device,
    n_samples: int = 10000,
    noise_scale: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate samples with known z, match to real dSprites images, return (z, factors).

    1. Sample z ~ N(0, sigma_i^2), generate images.
    2. Sample real images with known factors from dSprites.
    3. For each generated image, find nearest real image in L2 pixel space.
    4. Return (z_values [n, d], matched_factors [n, 5]).
    """
    model.eval()
    batch_size = min(512, n_samples)

    z_all = []
    gen_all = []

    remaining = n_samples
    while remaining > 0:
        b = min(batch_size, remaining)
        z = torch.randn(b, noise_dim, device=device)
        if noise_scale:
            z = z * torch.tensor(noise_scale, device=device)
        z_cond = torch.ones(b, 1, device=device)  # K=1, single class
        with torch.no_grad():
            gen = model(z, z_cond)
        z_all.append(z.cpu())
        gen_all.append(gen.cpu())
        remaining -= b

    z_vals = torch.cat(z_all, dim=0)  # (N, d)
    gen_imgs = torch.cat(gen_all, dim=0)  # (N, C, H, W)

    # Get real images with factors
    real_imgs, factors = data_sampler.sample_with_factors(n_samples)
    real_imgs = real_imgs.cpu()
    factors = factors.cpu()

    # Nearest-neighbor matching in flattened L2 pixel space (batched to avoid OOM)
    gen_flat = gen_imgs.flatten(1)  # (N, D)
    real_flat = real_imgs.flatten(1)  # (N, D)

    matched_factors = torch.zeros(n_samples, factors.shape[1])
    match_batch = 1000
    for i in range(0, n_samples, match_batch):
        end = min(i + match_batch, n_samples)
        dists = torch.cdist(gen_flat[i:end], real_flat)  # (batch, N)
        nn_idx = dists.argmin(dim=1)
        matched_factors[i:end] = factors[nn_idx]

    return z_vals.numpy(), matched_factors.numpy()


def compute_dci(
    z: np.ndarray,
    factors: np.ndarray,
) -> dict[str, float]:
    """Compute DCI disentanglement and completeness scores.

    Uses gradient-boosted trees to predict each factor from z.
    Disentanglement: how much each z_i focuses on a single factor.
    Completeness: how much each factor is captured by a single z_i.

    Args:
        z: (N, d) latent values
        factors: (N, n_factors) ground-truth factor values

    Returns:
        dict with dci_disentanglement, dci_completeness, and per-factor R2.
    """
    try:
        from sklearn.ensemble import GradientBoostingRegressor
    except ImportError:
        return {"dci_disentanglement": float("nan"), "dci_completeness": float("nan")}

    n_factors = factors.shape[1]
    d = z.shape[1]
    importance_matrix = np.zeros(
        (d, n_factors)
    )  # R[i, j] = importance of z_i for factor_j

    info: dict[str, float] = {}

    for j in range(n_factors):
        reg = GradientBoostingRegressor(
            n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42
        )
        reg.fit(z, factors[:, j])
        importance_matrix[:, j] = reg.feature_importances_
        info[f"dci_r2_factor{j}"] = float(reg.score(z, factors[:, j]))

    # Disentanglement: for each z_i, how concentrated is its importance across factors?
    # D_i = 1 - H(importance_i / sum) / log(n_factors)
    row_sums = importance_matrix.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-12)
    p_rows = importance_matrix / row_sums  # (d, n_factors)
    p_rows = np.maximum(p_rows, 1e-12)
    h_rows = -(p_rows * np.log(p_rows)).sum(axis=1)  # (d,)
    d_scores = 1.0 - h_rows / np.log(n_factors)
    # Weight by total importance of each z_i
    weights = row_sums.squeeze() / row_sums.sum()
    info["dci_disentanglement"] = float(np.sum(weights * d_scores))

    # Completeness: for each factor_j, how concentrated is its importance across z_i?
    col_sums = importance_matrix.sum(axis=0, keepdims=True)
    col_sums = np.maximum(col_sums, 1e-12)
    p_cols = importance_matrix / col_sums  # (d, n_factors)
    p_cols = np.maximum(p_cols, 1e-12)
    h_cols = -(p_cols * np.log(p_cols)).sum(axis=0)  # (n_factors,)
    c_scores = 1.0 - h_cols / np.log(d)
    info["dci_completeness"] = float(np.mean(c_scores))

    return info


def compute_mig(
    z: np.ndarray,
    factors: np.ndarray,
    n_bins: int = 20,
) -> dict[str, float]:
    """Compute Mutual Information Gap (MIG).

    Discretizes z into bins, computes MI(z_i, factor_j) for all pairs.
    MIG = mean over factors of (top_MI - 2nd_MI) / H(factor).

    Args:
        z: (N, d) latent values
        factors: (N, n_factors) ground-truth factor values
        n_bins: number of bins for discretizing z

    Returns:
        dict with mig score and per-factor gaps.
    """
    d = z.shape[1]
    n_factors = factors.shape[1]

    # Discretize z into bins
    z_discrete = np.zeros_like(z, dtype=int)
    for i in range(d):
        z_discrete[:, i] = np.digitize(
            z[:, i], np.linspace(z[:, i].min(), z[:, i].max(), n_bins + 1)[1:-1]
        )

    # Discretize factors (some are already discrete, but be safe)
    f_discrete = np.zeros_like(factors, dtype=int)
    for j in range(n_factors):
        vals = np.unique(factors[:, j])
        if len(vals) <= 50:
            # Already discrete enough — use value-based encoding
            val_to_idx = {v: i for i, v in enumerate(vals)}
            f_discrete[:, j] = np.array([val_to_idx[v] for v in factors[:, j]])
        else:
            f_discrete[:, j] = np.digitize(
                factors[:, j],
                np.linspace(factors[:, j].min(), factors[:, j].max(), n_bins + 1)[1:-1],
            )

    # Compute MI(z_i, factor_j) for all pairs
    mi_matrix = np.zeros((d, n_factors))
    for i in range(d):
        for j in range(n_factors):
            mi_matrix[i, j] = _mutual_information(z_discrete[:, i], f_discrete[:, j])

    # Entropy of each factor
    h_factors = np.array([_entropy(f_discrete[:, j]) for j in range(n_factors)])

    # MIG: for each factor, gap between top two MI values
    info: dict[str, float] = {}
    gaps = []
    for j in range(n_factors):
        sorted_mi = np.sort(mi_matrix[:, j])[::-1]
        gap = (sorted_mi[0] - sorted_mi[1]) / max(h_factors[j], 1e-12)
        gaps.append(gap)
        info[f"mig_factor{j}"] = float(gap)

    info["mig"] = float(np.mean(gaps))
    return info


def _mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Compute MI between two discrete arrays."""
    # Joint distribution
    xy = np.stack([x, y], axis=1)
    unique_pairs, pair_counts = np.unique(xy, axis=0, return_counts=True)
    p_xy = pair_counts / pair_counts.sum()

    # Marginals
    _, x_counts = np.unique(x, return_counts=True)
    p_x = x_counts / x_counts.sum()
    _, y_counts = np.unique(y, return_counts=True)
    p_y = y_counts / y_counts.sum()

    # MI = sum p(x,y) log(p(x,y) / (p(x)p(y)))
    x_map = {v: i for i, v in enumerate(np.unique(x))}
    y_map = {v: i for i, v in enumerate(np.unique(y))}

    mi = 0.0
    for (xi, yi), pxy in zip(unique_pairs, p_xy):
        px = p_x[x_map[xi]]
        py = p_y[y_map[yi]]
        if pxy > 0 and px > 0 and py > 0:
            mi += pxy * np.log(pxy / (px * py))
    return float(mi)


def _entropy(x: np.ndarray) -> float:
    """Compute entropy of a discrete array."""
    _, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def compute_disentanglement_metrics(
    model: nn.Module,
    data_sampler,
    noise_dim: int,
    device: torch.device,
    noise_scale: list[float] | None = None,
    n_samples: int = 10000,
) -> dict[str, float]:
    """Full disentanglement evaluation: DCI + MIG.

    Generates samples, matches to real dSprites, computes metrics.
    """
    z, factors = _match_gen_to_data(
        model, data_sampler, noise_dim, device, n_samples, noise_scale
    )
    info: dict[str, float] = {}
    info.update(compute_dci(z, factors))
    info.update(compute_mig(z, factors))
    return info
