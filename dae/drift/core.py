"""Core drifting field computation.

Uses bidirectional softmax normalization (Algorithm 2 from the drifting paper).
"""

from __future__ import annotations

import torch


def compute_drift(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float = 0.05,
    attract_data: float = 1.0,
    repel_gen: float = 1.0,
) -> torch.Tensor:
    """Compute base drift field V using bidirectional softmax normalization.

    Algorithm 2 from the drifting paper: geometric mean of row & col softmax.

    Args:
        gen: Generated samples (G, D)
        pos: Data samples (P, D)
        temp: Kernel temperature
        attract_data: Weight for data-attraction drift
        repel_gen: Weight for gen-repulsion drift

    Returns:
        V: Drift field (G, D)
    """
    G = gen.shape[0]

    dist_pos = torch.cdist(gen, pos, p=2)
    dist_neg = torch.cdist(gen, gen, p=2)
    dist_neg = dist_neg + torch.eye(G, device=gen.device) * 1e6

    logit = torch.cat([-dist_pos / temp, -dist_neg / temp], dim=1)

    A_row = torch.softmax(logit, dim=1)
    A_col = torch.softmax(logit, dim=0)
    A = torch.sqrt(A_row * A_col)

    A_pos = A[:, : pos.shape[0]]
    A_neg = A[:, pos.shape[0] :]

    W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)
    W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)

    return attract_data * (W_pos @ pos) - repel_gen * (W_neg @ gen)


def _compute_drift_notebook(gen, pos, temp, attract_data, repel_gen):
    """TEMPORARY: exact notebook raw-exp kernel for debugging."""
    targets = torch.cat([gen, pos], dim=0)
    G = gen.shape[0]
    dist = torch.cdist(gen, targets)
    dist[:, :G].fill_diagonal_(1e6)
    kernel = (-dist / temp).exp()
    normalizer = kernel.sum(dim=-1, keepdim=True) * kernel.sum(dim=-2, keepdim=True)
    normalizer = normalizer.clamp_min(1e-12).sqrt()
    nk = kernel / normalizer
    pos_coeff = nk[:, G:] * nk[:, :G].sum(dim=-1, keepdim=True)
    neg_coeff = nk[:, :G] * nk[:, G:].sum(dim=-1, keepdim=True)
    return attract_data * (pos_coeff @ targets[G:]) - repel_gen * (
        neg_coeff @ targets[:G]
    )


def compute_drift_wta(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
) -> torch.Tensor:
    """WTA drift: hard Voronoi assignment of data to nearest category centroid.

    Args:
        gen: Generated samples, L2-normalised (G, D)
        pos: Data samples, L2-normalised (P, D)
        labels: Category index per gen sample (G,)
        K: Number of categories
        temp: Kernel temperature

    Returns:
        V: Drift field (G, D)
    """
    G = gen.shape[0]
    device = gen.device

    # Per-category centroids
    centroids = torch.zeros(K, gen.shape[1], device=device)
    fallback = gen.mean(0)
    for c in range(K):
        m = labels == c
        centroids[c] = gen[m].mean(0) if m.any() else fallback

    # Hard WTA: assign each data point to nearest centroid
    data_labels = torch.cdist(pos, centroids).argmin(dim=1)

    # V+ per category: row-softmax kernel-weighted mean of assigned data
    V_pos = torch.zeros_like(gen)
    for c in range(K):
        gen_mask = labels == c
        if not gen_mask.any():
            continue
        data_mask = data_labels == c
        gen_c = gen[gen_mask]
        pos_c = pos[data_mask] if data_mask.any() else pos
        k = torch.exp(-torch.cdist(gen_c, pos_c) / temp)
        k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_pos[gen_mask] = k @ pos_c

    # V- global: bidirectional softmax repulsion
    dist_neg = torch.cdist(gen, gen) + torch.eye(G, device=device) * 1e6
    logit = -dist_neg / temp
    A = torch.sqrt(torch.softmax(logit, dim=1) * torch.softmax(logit, dim=0))
    V_neg = A @ gen

    return V_pos - V_neg


def compute_drift_conditional(
    gen: torch.Tensor,
    pos: torch.Tensor,
    cond: torch.Tensor,
    temp: float = 0.05,
    cohesion_strength: float = 0.1,
    separation_strength: float = 0.0,
    attract_data: float = 1.0,
    repel_gen: float = 1.0,
) -> torch.Tensor:
    """Drift with class-conditioned intra-particle cohesion/separation.

    V_total = attract_data * V+ - repel_gen * V-       (base: attract data, repel gen)
            + cohesion_strength * V_same                (attract toward same-label centroid)
            - separation_strength * V_diff              (repel from diff-label centroid)

    Args:
        gen: Generated samples (G, D)
        pos: Data samples (P, D)
        cond: One-hot conditioning vectors (G, C)
        temp: Kernel temperature
        cohesion_strength: Attract same-code particles toward centroid
        separation_strength: Repel diff-code particles from centroid
        attract_data: Weight for data-attraction drift
        repel_gen: Weight for gen-repulsion drift

    Returns:
        V: Drift vectors (G, D)
    """
    V_base = compute_drift(gen, pos, temp, attract_data, repel_gen)

    if cohesion_strength == 0.0 and separation_strength == 0.0:
        return V_base

    G = gen.shape[0]
    labels = cond.argmax(dim=-1)

    dist = torch.cdist(gen, gen) + torch.eye(G, device=gen.device) * 1e6
    kernel_mat = (-dist / temp).exp()

    same_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
    same_mask.fill_diagonal_(0.0)

    if cohesion_strength != 0.0:
        sw = kernel_mat * same_mask
        sw = sw / sw.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_same = sw @ gen - gen
    else:
        V_same = torch.zeros_like(gen)

    if separation_strength != 0.0:
        diff_mask = (labels.unsqueeze(1) != labels.unsqueeze(0)).float()
        dw = kernel_mat * diff_mask
        dw = dw / dw.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_diff = dw @ gen - gen
    else:
        V_diff = torch.zeros_like(gen)

    return V_base + cohesion_strength * V_same - separation_strength * V_diff
