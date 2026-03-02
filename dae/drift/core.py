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


def _rms(v: torch.Tensor) -> float:
    """Root-mean-square norm of a tensor (scalar)."""
    return torch.mean(v**2).item() ** 0.5


def compute_V(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temp: float,
    mask_self: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algorithm 2 from paper: K_B joint-normalized drift field.

    V(x_i) = weighted_mean(y_pos) - weighted_mean(y_neg),
    where weights use the geometric mean of row/col softmax over [y_pos, y_neg].

    Args:
        x:         Query points (N, D)
        y_pos:     Attract x toward these (N_pos, D)
        y_neg:     Repel x from these (N_neg, D)
        temp:      Kernel temperature
        mask_self: If True and N == N_neg, mask x_i == y_neg_i diagonal

    Returns:
        V, V_pos, V_neg: Drift field and its attraction/repulsion components (N, D) each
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

    V_pos = W_pos @ y_pos
    V_neg = W_neg @ y_neg
    return V_pos - V_neg, V_pos, V_neg


def compute_drift(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float,
) -> tuple[torch.Tensor, dict]:
    """Unconditional drift: y_neg = gen (self-repulsion).

    Convenience wrapper for compute_V used in mode=base.

    Returns:
        V:     Drift field (N, D)
        norms: Dict with vpos_rms, vneg_rms
    """
    V, V_pos, V_neg = compute_V(gen, pos, gen, temp, mask_self=True)
    return V, {"vpos_rms": _rms(V_pos), "vneg_rms": _rms(V_neg)}


def _wta_voronoi(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-category centroids and hard Voronoi data assignment.

    Args:
        gen:    Generated samples (G, D)
        pos:    Data samples (P, D)
        labels: Category index per gen sample (G,)
        K:      Number of categories

    Returns:
        centroids:   (K, D) per-category centroids
        data_labels: (P,) Voronoi assignment of data points
    """
    device = gen.device
    centroids = torch.zeros(K, gen.shape[1], device=device)
    fallback = gen.mean(0)
    for c in range(K):
        m = labels == c
        centroids[c] = gen[m].mean(0) if m.any() else fallback
    data_labels = torch.cdist(pos, centroids).argmin(dim=1)
    return centroids, data_labels


def _wta_vpos(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    data_labels: torch.Tensor,
    K: int,
    temp: float,
) -> torch.Tensor:
    """Per-class row-softmax V+ attraction."""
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
    return V_pos


def _wta_vneg(
    gen: torch.Tensor,
    temp: float,
    gen_dists: torch.Tensor | None = None,
) -> torch.Tensor:
    """Global bidirectional (K_B) V- repulsion over all gen."""
    G = gen.shape[0]
    device = gen.device
    if gen_dists is not None:
        dist_neg = gen_dists + torch.eye(G, device=device) * 1e6
    else:
        dist_neg = torch.cdist(gen, gen) + torch.eye(G, device=device) * 1e6
    logit = -dist_neg / temp
    A_row = torch.softmax(logit, dim=1)
    A_col = torch.softmax(logit, dim=0)
    A = torch.sqrt(A_row * A_col)
    return A @ gen


def compute_drift_wta(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
    gen_dists: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """WTA drift: hard Voronoi assignment with global self-repulsion.

    V+ per category: row-softmax kernel over assigned data only.
    V- global: K_B bidirectional over all gen.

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
        norms:       Dict with vpos_rms, vneg_rms
    """
    _, data_labels = _wta_voronoi(gen, pos, labels, K)
    V_pos = _wta_vpos(gen, pos, labels, data_labels, K, temp)
    V_neg = _wta_vneg(gen, temp, gen_dists)
    return (
        V_pos - V_neg,
        data_labels,
        {"vpos_rms": _rms(V_pos), "vneg_rms": _rms(V_neg)},
    )


def compute_drift_wta_repel(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
    alpha: float = 0.5,
    gen_dists: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """H1: WTA + intra-class bidirectional-softmax repulsion.

    Same V+/V- as WTA, plus V_intra: per-class K_B repulsion among
    same-class generators to prevent within-class collapse.

    V = V_pos - V_neg - alpha * V_intra
    """
    device = gen.device
    _, data_labels = _wta_voronoi(gen, pos, labels, K)
    V_pos = _wta_vpos(gen, pos, labels, data_labels, K, temp)
    V_neg = _wta_vneg(gen, temp, gen_dists)

    # V_intra: per-class bidirectional-softmax repulsion
    V_intra = torch.zeros_like(gen)
    for c in range(K):
        mask = labels == c
        n_c = mask.sum().item()
        if n_c < 2:
            continue
        gen_c = gen[mask]
        dist_c = torch.cdist(gen_c, gen_c) + torch.eye(n_c, device=device) * 1e6
        logit_c = -dist_c / temp
        A_row = torch.softmax(logit_c, dim=1)
        A_col = torch.softmax(logit_c, dim=0)
        A_c = torch.sqrt(A_row * A_col)
        V_intra[mask] = A_c @ gen_c  # weighted mean position of same-class gen

    norms = {
        "vpos_rms": _rms(V_pos),
        "vneg_rms": _rms(V_neg),
        "vintra_rms": _rms(alpha * V_intra),
    }
    return V_pos - V_neg - alpha * V_intra, data_labels, norms


def compute_drift_wta_soft(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
    assign_temp: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """H2: WTA with soft assignment for V+.

    Instead of hard Voronoi, data points get soft weights over categories
    via softmax(-dist / (assign_temp * temp)). V+ kernel is weighted by
    soft assignment probabilities. V- is global K_B as usual.
    Still returns hard data_labels for metrics.
    """
    centroids, data_labels = _wta_voronoi(gen, pos, labels, K)

    # Soft assignment weights: (P, K)
    dist_to_centroids = torch.cdist(pos, centroids)  # (P, K)
    soft_weights = torch.softmax(-dist_to_centroids / (assign_temp * temp), dim=1)

    # V+: per-class row-softmax attraction, weighted by soft assignment
    V_pos = torch.zeros_like(gen)
    for c in range(K):
        gen_mask = labels == c
        if not gen_mask.any():
            continue
        gen_c = gen[gen_mask]
        # Weight each data point by its soft assignment to class c
        w_c = soft_weights[:, c]  # (P,)
        active = w_c > 1e-8
        if not active.any():
            continue
        pos_active = pos[active]
        w_active = w_c[active]
        k = torch.exp(-torch.cdist(gen_c, pos_active) / temp)  # (G_c, P_active)
        k = k * w_active.unsqueeze(0)  # weight by soft assignment
        k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_pos[gen_mask] = k @ pos_active

    V_neg = _wta_vneg(gen, temp)
    return (
        V_pos - V_neg,
        data_labels,
        {"vpos_rms": _rms(V_pos), "vneg_rms": _rms(V_neg)},
    )


def compute_drift_wta_local(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """H3: Two-level Voronoi — each generator pulls only its local data.

    Level 1: data → category centroid (same as WTA).
    Level 2: within each category, data → nearest individual generator.
    Each gen_i pulls only its locally-assigned data subset.
    V- is global K_B as usual.
    """
    _, data_labels = _wta_voronoi(gen, pos, labels, K)

    # V+: two-level local assignment
    V_pos = torch.zeros_like(gen)
    for c in range(K):
        gen_mask = labels == c
        if not gen_mask.any():
            continue
        data_mask = data_labels == c
        if not data_mask.any():
            continue
        gen_c = gen[gen_mask]  # (G_c, D)
        pos_c = pos[data_mask]  # (P_c, D)

        # Level 2: assign each data point to nearest gen within this class
        local_assign = torch.cdist(pos_c, gen_c).argmin(dim=1)  # (P_c,)

        # Each gen_i attracts only its locally-assigned data
        gen_indices = gen_mask.nonzero(as_tuple=True)[0]
        for i, gi in enumerate(gen_indices):
            local_data = pos_c[local_assign == i]
            if local_data.shape[0] == 0:
                continue
            k = torch.exp(-torch.cdist(gen[gi : gi + 1], local_data) / temp)  # (1, P_i)
            k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)
            V_pos[gi] = (k @ local_data).squeeze(0)

    V_neg = _wta_vneg(gen, temp)
    return (
        V_pos - V_neg,
        data_labels,
        {"vpos_rms": _rms(V_pos), "vneg_rms": _rms(V_neg)},
    )


def compute_drift_conditional(
    gen: torch.Tensor,
    pos: torch.Tensor,
    cond: torch.Tensor,
    temp: float = 0.05,
    cohesion_strength: float = 0.1,
    separation_strength: float = 0.0,
) -> tuple[torch.Tensor, dict]:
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
        V:     Drift vectors (G, D)
        norms: Dict with vpos_rms, vneg_rms, vcoh_rms
    """
    V_base, base_norms = compute_drift(gen, pos, temp)

    if cohesion_strength == 0.0 and separation_strength == 0.0:
        return V_base, base_norms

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

    coh_term = cohesion_strength * V_same - separation_strength * V_diff
    norms = {**base_norms, "vcoh_rms": _rms(coh_term)}
    return V_base + coh_term, norms
