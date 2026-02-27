"""Core drifting field computation.

Mirrors the reference drifting-model/drifting.py (Algorithm 2).

Key function: compute_V(x, y_pos, y_neg, temp) — the general form where
y_pos and y_neg can be different sets, enabling both unconditional and
class-conditional use-cases.

  mode=base : compute_V(gen, data, gen,   T)  -- self-repulsion
  mode=wta  : compute_V(gen_c, pos_c, other_gen, T) per category -- cross-class repulsion
  mode=cohesion: compute_V(gen, data, gen, T) + cohesion terms
"""

from __future__ import annotations

import torch


def compute_V(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temp: float,
    mask_self: bool = False,
) -> torch.Tensor:
    """Algorithm 2 from paper: K_B joint-normalized drift field.

    V(x_i) = weighted_mean(y_pos) - weighted_mean(y_neg),
    where weights use the geometric mean of row/col softmax over [y_pos, y_neg].

    Args:
        x:        Query points (N, D)
        y_pos:    Attract x toward these (N_pos, D)
        y_neg:    Repel x from these (N_neg, D)
        temp:     Kernel temperature
        mask_self: If True and N == N_neg, mask x_i == y_neg_i diagonal

    Returns:
        V: Drift field (N, D)
    """
    N = x.shape[0]
    N_pos = y_pos.shape[0]
    device = x.device

    dist_pos = torch.cdist(x, y_pos, p=2)  # (N, N_pos)
    dist_neg = torch.cdist(x, y_neg, p=2)  # (N, N_neg)

    if mask_self and N == y_neg.shape[0]:
        dist_neg = dist_neg + torch.eye(N, device=device) * 1e6

    logit = torch.cat([-dist_pos / temp, -dist_neg / temp], dim=1)  # (N, N_pos+N_neg)

    A_row = torch.softmax(logit, dim=1)  # row softmax (over y)
    A_col = torch.softmax(logit, dim=0)  # col softmax (over x)
    A = torch.sqrt(A_row * A_col)  # K_B: geometric mean

    A_pos = A[:, :N_pos]
    A_neg = A[:, N_pos:]

    W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)
    W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)

    return W_pos @ y_pos - W_neg @ y_neg


def compute_drift(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float,
) -> torch.Tensor:
    """Unconditional drift: y_neg = gen (self-repulsion).

    Convenience wrapper for compute_V used in mode=base.
    """
    return compute_V(gen, pos, gen, temp, mask_self=True)


def compute_drift_wta(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
    gen_dists: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """WTA drift: hard Voronoi assignment with global self-repulsion.

    V+ per category: row-softmax kernel over assigned data only (pulls each
    class toward its Voronoi partition of the data).
    V- global: K_B bidirectional over all gen (spreads all gen, within-class
    and cross-class alike) — same as mode=base.

    Separate V+/V- avoids the K_B imbalance that arises when N_neg >> N_pos
    (e.g. K=8 classes: 7x more neg than pos, joint softmax would make W_neg
    dominate and push gen outside the data support).

    Args:
        gen:       Generated samples (G, D)
        pos:       Data samples (P, D)
        labels:    Category index per gen sample (G,)
        K:         Number of categories
        temp:      Kernel temperature
        gen_dists: Optional precomputed (G, G) L2 distance matrix for V-

    Returns:
        V:           Drift field (G, D)
        data_labels: Voronoi assignment of data points (P,)
    """
    device = gen.device
    G = gen.shape[0]

    # Per-category centroids
    centroids = torch.zeros(K, gen.shape[1], device=device)
    fallback = gen.mean(0)
    for c in range(K):
        m = labels == c
        centroids[c] = gen[m].mean(0) if m.any() else fallback

    # Hard WTA: assign each data point to nearest centroid
    data_labels = torch.cdist(pos, centroids).argmin(dim=1)

    # V+: per-class row-softmax attraction to assigned data
    V_pos = torch.zeros_like(gen)
    for c in range(K):
        gen_mask = labels == c
        if not gen_mask.any():
            continue
        data_mask = data_labels == c
        gen_c = gen[gen_mask]
        pos_c = pos[data_mask] if data_mask.any() else pos

        k = torch.exp(-torch.cdist(gen_c, pos_c) / temp)  # (G_c, P_c)
        k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)  # row-normalize
        V_pos[gen_mask] = k @ pos_c  # weighted mean of data

    # V-: global bidirectional (K_B) repulsion over all gen — same as mode=base
    if gen_dists is not None:
        dist_neg = gen_dists + torch.eye(G, device=device) * 1e6
    else:
        dist_neg = torch.cdist(gen, gen) + torch.eye(G, device=device) * 1e6
    logit = -dist_neg / temp
    A_row = torch.softmax(logit, dim=1)
    A_col = torch.softmax(logit, dim=0)
    A = torch.sqrt(A_row * A_col)
    V_neg = A @ gen  # (G, D) weighted position

    return V_pos - V_neg, data_labels


def compute_drift_conditional(
    gen: torch.Tensor,
    pos: torch.Tensor,
    cond: torch.Tensor,
    temp: float = 0.05,
    cohesion_strength: float = 0.1,
    separation_strength: float = 0.0,
) -> torch.Tensor:
    """Cohesion drift: base compute_V + intra-particle cohesion/separation.

    V_total = V_base + cohesion_strength * V_same - separation_strength * V_diff

    Args:
        gen:                  Generated samples (G, D)
        pos:                  Data samples (P, D)
        cond:                 One-hot conditioning vectors (G, C)
        temp:                 Kernel temperature
        cohesion_strength:    Attract same-code particles toward centroid
        separation_strength:  Repel diff-code particles from centroid

    Returns:
        V: Drift vectors (G, D)
    """
    V_base = compute_drift(gen, pos, temp)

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
