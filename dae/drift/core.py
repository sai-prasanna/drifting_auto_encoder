"""Core drifting field computation.

Mirrors the reference drifting-model/drifting.py (Algorithm 2).

All public functions accept ``temps: torch.Tensor`` (shape (T,)) and return
drift fields of shape (T, N, D).  The temperature loop that previously lived in
loss.py is now vectorised here: distances are computed once and all T softmax
passes run in parallel via broadcasting.

  mode=base              : compute_V(gen, data, gen, temps)  -- self-repulsion
  mode=wta               : compute_drift_wta -- hard Voronoi, global K_B
  mode=cohesion          : compute_drift_conditional -- K_B + same-class cohesion (L=1)
  mode=cohesion_factorial: compute_drift_cohesion_factorial -- K_B + per-factor marginal cohesion
  mode=cohesion_residual : compute_drift_cohesion_residual  -- K_B + sequential residual cohesion
"""

from __future__ import annotations

import torch


def _rms(v: torch.Tensor) -> float:
    """Root-mean-square norm of a tensor (scalar)."""
    return torch.mean(v**2).item() ** 0.5


def _sum_rms(v: torch.Tensor) -> float:
    """Sum of per-temperature RMS norms for a (T, N, D) tensor."""
    return sum(_rms(v[t]) for t in range(v.shape[0]))


def compute_V(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algorithm 2 from paper: K_B joint-normalised drift field, batched over T temps.

    Args:
        x:         Query points (N, D)
        y_pos:     Attract x toward these (N_pos, D)
        y_neg:     Repel x from these (N_neg, D)
        temps:     Kernel temperatures (T,)

    Returns:
        V, V_pos, V_neg: Drift field and components (T, N, D) each
    """
    N = x.shape[0]
    N_pos = y_pos.shape[0]
    T = temps.shape[0]
    device = x.device

    dist_pos = torch.cdist(x, y_pos, p=2)  # (N, N_pos)
    dist_neg = torch.cdist(x, y_neg, p=2)  # (N, N_neg)

    if N == y_neg.shape[0]:
        dist_neg = dist_neg + torch.eye(N, device=device) * 1e6

    dist_all = torch.cat([dist_pos, dist_neg], dim=1)  # (N, N_pos+N_neg)
    logit = -dist_all.unsqueeze(0) / temps[:, None, None]  # (T, N, N_pos+N_neg)

    A_row = torch.softmax(logit, dim=2)  # row softmax (over y)
    A_col = torch.softmax(logit, dim=1)  # col softmax (over x)
    A = torch.sqrt(A_row * A_col)  # K_B geometric mean (T, N, N_pos+N_neg)

    A_pos = A[:, :, :N_pos]  # (T, N, N_pos)
    A_neg = A[:, :, N_pos:]  # (T, N, N_neg)

    W_pos = A_pos * A_neg.sum(dim=2, keepdim=True)  # (T, N, N_pos)
    W_neg = A_neg * A_pos.sum(dim=2, keepdim=True)  # (T, N, N_neg)

    y_pos_e = y_pos.unsqueeze(0).expand(T, -1, -1)  # (T, N_pos, D)
    y_neg_e = y_neg.unsqueeze(0).expand(T, -1, -1)  # (T, N_neg, D)
    V_pos = torch.bmm(W_pos, y_pos_e)  # (T, N, D)
    V_neg = torch.bmm(W_neg, y_neg_e)  # (T, N, D)
    return V_pos - V_neg, V_pos, V_neg


def compute_drift(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temps: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """Unconditional drift: y_neg = gen (self-repulsion), batched over T temps.

    Returns:
        V:     Drift field (T, G, D)
        norms: Dict with vpos_rms, vneg_rms (summed over temperatures)
    """
    V, V_pos, V_neg = compute_V(gen, pos, gen, temps)
    return V, {"vpos_rms": _sum_rms(V_pos), "vneg_rms": _sum_rms(V_neg)}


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
    temps: torch.Tensor,
) -> torch.Tensor:
    """Per-class row-softmax V+ attraction, batched over T temps. Returns (T, G, D)."""
    T = temps.shape[0]
    V_pos = torch.zeros(T, *gen.shape, device=gen.device)
    for c in range(K):
        gen_mask = labels == c
        if not gen_mask.any():
            continue
        data_mask = data_labels == c
        gen_c = gen[gen_mask]
        pos_c = pos[data_mask] if data_mask.any() else pos
        dist_c = torch.cdist(gen_c, pos_c)  # (G_c, P_c) — computed once
        k = torch.exp(-dist_c.unsqueeze(0) / temps[:, None, None])  # (T, G_c, P_c)
        k = k / k.sum(dim=2, keepdim=True).clamp_min(1e-12)
        V_pos[:, gen_mask] = torch.bmm(k, pos_c.unsqueeze(0).expand(T, -1, -1))
    return V_pos


def _wta_vneg(
    gen: torch.Tensor,
    temps: torch.Tensor,
    gen_dists: torch.Tensor | None = None,
) -> torch.Tensor:
    """Global bidirectional (K_B) V- repulsion, batched over T temps. Returns (T, G, D)."""
    G = gen.shape[0]
    T = temps.shape[0]
    device = gen.device
    if gen_dists is not None:
        dist = gen_dists + torch.eye(G, device=device) * 1e6
    else:
        dist = torch.cdist(gen, gen) + torch.eye(G, device=device) * 1e6
    logit = -dist.unsqueeze(0) / temps[:, None, None]  # (T, G, G)
    A_row = torch.softmax(logit, dim=2)
    A_col = torch.softmax(logit, dim=1)
    A = torch.sqrt(A_row * A_col)  # (T, G, G)
    return torch.bmm(A, gen.unsqueeze(0).expand(T, -1, -1))  # (T, G, D)


def compute_drift_wta(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temps: torch.Tensor,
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
        temps:     Kernel temperatures (T,)
        gen_dists: Optional precomputed (G, G) L2 distance matrix for V-

    Returns:
        V:           Drift field (T, G, D)
        data_labels: Voronoi assignment of data points (P,)
        norms:       Dict with vpos_rms, vneg_rms (summed over temps)
    """
    _, data_labels = _wta_voronoi(gen, pos, labels, K)
    V_pos = _wta_vpos(gen, pos, labels, data_labels, K, temps)
    V_neg = _wta_vneg(gen, temps, gen_dists)
    return (
        V_pos - V_neg,
        data_labels,
        {"vpos_rms": _sum_rms(V_pos), "vneg_rms": _sum_rms(V_neg)},
    )


def compute_drift_wta_repel(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temps: torch.Tensor,
    alpha: float = 0.5,
    gen_dists: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """H1: WTA + intra-class bidirectional-softmax repulsion.

    Same V+/V- as WTA, plus V_intra: per-class K_B repulsion among
    same-class generators to prevent within-class collapse.

    V = V_pos - V_neg - alpha * V_intra  (T, G, D)
    """
    T = temps.shape[0]
    device = gen.device
    _, data_labels = _wta_voronoi(gen, pos, labels, K)
    V_pos = _wta_vpos(gen, pos, labels, data_labels, K, temps)
    V_neg = _wta_vneg(gen, temps, gen_dists)

    V_intra = torch.zeros(T, *gen.shape, device=device)
    for c in range(K):
        mask = labels == c
        n_c = mask.sum().item()
        if n_c < 2:
            continue
        gen_c = gen[mask]
        dist_c = torch.cdist(gen_c, gen_c) + torch.eye(n_c, device=device) * 1e6
        logit_c = -dist_c.unsqueeze(0) / temps[:, None, None]  # (T, G_c, G_c)
        A_row = torch.softmax(logit_c, dim=2)
        A_col = torch.softmax(logit_c, dim=1)
        A_c = torch.sqrt(A_row * A_col)
        V_intra[:, mask] = torch.bmm(A_c, gen_c.unsqueeze(0).expand(T, -1, -1))

    norms = {
        "vpos_rms": _sum_rms(V_pos),
        "vneg_rms": _sum_rms(V_neg),
        "vintra_rms": _sum_rms(alpha * V_intra),
    }
    return V_pos - V_neg - alpha * V_intra, data_labels, norms


def compute_drift_wta_soft(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temps: torch.Tensor,
    assign_temp: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """H2: WTA with soft assignment for V+, batched over T temps.

    Soft assignment weights softmax(-dist / (assign_temp * temp)) vary per
    temperature, so dist(pos, centroids) is computed once and all T weight
    tensors are derived via broadcasting.  V+ kernel similarly batched.
    """
    T = temps.shape[0]
    centroids, data_labels = _wta_voronoi(gen, pos, labels, K)

    # Soft assignment: (T, P, K) — varies per temp
    dist_to_centroids = torch.cdist(pos, centroids)  # (P, K)
    soft_weights = torch.softmax(
        -dist_to_centroids.unsqueeze(0) / (assign_temp * temps[:, None, None]),
        dim=2,
    )  # (T, P, K)

    # V+: per-class, batched over temps; use all pos (no per-temp filtering)
    V_pos = torch.zeros(T, *gen.shape, device=gen.device)
    for c in range(K):
        gen_mask = labels == c
        if not gen_mask.any():
            continue
        gen_c = gen[gen_mask]
        w_c = soft_weights[:, :, c]  # (T, P)
        dist_c = torch.cdist(gen_c, pos)  # (G_c, P) — once
        k = torch.exp(-dist_c.unsqueeze(0) / temps[:, None, None])  # (T, G_c, P)
        k = k * w_c.unsqueeze(1)  # (T, G_c, P)
        k = k / k.sum(dim=2, keepdim=True).clamp_min(1e-12)
        V_pos[:, gen_mask] = torch.bmm(k, pos.unsqueeze(0).expand(T, -1, -1))

    V_neg = _wta_vneg(gen, temps)
    return (
        V_pos - V_neg,
        data_labels,
        {"vpos_rms": _sum_rms(V_pos), "vneg_rms": _sum_rms(V_neg)},
    )


def compute_drift_wta_local(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """H3: Two-level Voronoi — each generator pulls only its local data.

    Level 1: data → category centroid (same as WTA).
    Level 2: within each category, data → nearest individual generator.
    Each gen_i pulls only its locally-assigned data subset.
    Per-generator cdist is computed once; temps are vectorised within each gen.
    V- is global K_B as usual.
    """
    T = temps.shape[0]
    device = gen.device
    _, data_labels = _wta_voronoi(gen, pos, labels, K)

    V_pos = torch.zeros(T, *gen.shape, device=device)
    for c in range(K):
        gen_mask = labels == c
        if not gen_mask.any():
            continue
        data_mask = data_labels == c
        if not data_mask.any():
            continue
        gen_c = gen[gen_mask]  # (G_c, D)
        pos_c = pos[data_mask]  # (P_c, D)

        local_assign = torch.cdist(pos_c, gen_c).argmin(dim=1)  # (P_c,)
        gen_indices = gen_mask.nonzero(as_tuple=True)[0]
        for i, gi in enumerate(gen_indices):
            local_data = pos_c[local_assign == i]
            if local_data.shape[0] == 0:
                continue
            dist_i = torch.cdist(gen[gi : gi + 1], local_data)  # (1, P_i) — once
            k = torch.exp(-dist_i.unsqueeze(0) / temps[:, None, None])  # (T, 1, P_i)
            k = k / k.sum(dim=2, keepdim=True).clamp_min(1e-12)
            V_pos[:, gi] = torch.bmm(
                k, local_data.unsqueeze(0).expand(T, -1, -1)
            ).squeeze(1)

    V_neg = _wta_vneg(gen, temps)
    return (
        V_pos - V_neg,
        data_labels,
        {"vpos_rms": _sum_rms(V_pos), "vneg_rms": _sum_rms(V_neg)},
    )


def compute_drift_wta_factorial(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Per-factor marginal WTA for L independent categorical factors.

    For each factor l:
      - Marginal centroids: mean of gen with c_l=k (over all other factors)
      - Voronoi: assign data to factor-l cells by nearest marginal centroid
      - V_l+: row-softmax attraction to factor-l-assigned data

    V = (1/L) * sum_l V_l+  -  V-   (single shared global repulsion)

    Args:
        gen:    Generated samples (G, D)
        pos:    Data samples (P, D)
        labels: Integer factor assignments (G, L)
        K:      Categories per factor (same for all factors)
        temps:  Kernel temperatures (T,)

    Returns:
        V:                    Drift field (T, G, D)
        data_labels_combined: Mixed-radix cell index per data point (P,)
        norms:                Dict with vpos_rms, vneg_rms
    """
    L = labels.shape[1]
    T = temps.shape[0]
    G, D = gen.shape
    device = gen.device

    V_pos_total = torch.zeros(T, G, D, device=device)
    data_labels_per_factor: list[torch.Tensor] = []

    for fl in range(L):
        labels_l = labels[:, fl]  # (G,)

        # Marginal centroids for factor l (average over all other factor assignments)
        centroids_l = torch.zeros(K, D, device=device)
        fallback = gen.mean(0)
        for k in range(K):
            mask = labels_l == k
            centroids_l[k] = gen[mask].mean(0) if mask.any() else fallback

        # Voronoi-assign data to factor-l cells
        data_labels_l = torch.cdist(pos, centroids_l).argmin(dim=1)  # (P,)
        data_labels_per_factor.append(data_labels_l)

        # V_l+: row-softmax attraction per category
        V_pos_l = torch.zeros(T, G, D, device=device)
        for k in range(K):
            gen_mask = labels_l == k
            if not gen_mask.any():
                continue
            data_mask = data_labels_l == k
            gen_c = gen[gen_mask]
            pos_c = pos[data_mask] if data_mask.any() else pos
            dist_c = torch.cdist(gen_c, pos_c)  # (G_c, P_c)
            kw = torch.exp(-dist_c.unsqueeze(0) / temps[:, None, None])  # (T, G_c, P_c)
            kw = kw / kw.sum(dim=2, keepdim=True).clamp_min(1e-12)
            V_pos_l[:, gen_mask] = torch.bmm(kw, pos_c.unsqueeze(0).expand(T, -1, -1))

        V_pos_total = V_pos_total + V_pos_l

    V_pos_total = V_pos_total / L
    V_neg = _wta_vneg(gen, temps)

    # Combined label: mixed-radix encoding (c_0*K^(L-1) + c_1*K^(L-2) + ...)
    data_labels_combined = data_labels_per_factor[0].clone()
    for fl in range(1, L):
        data_labels_combined = data_labels_combined * K + data_labels_per_factor[fl]

    return (
        V_pos_total - V_neg,
        data_labels_combined,
        {"vpos_rms": _sum_rms(V_pos_total), "vneg_rms": _sum_rms(V_neg)},
    )


def compute_drift_wta_factorial_soft(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temps: torch.Tensor,
    assign_temp: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Per-factor intra-group K_B drifting.

    For each factor l, category k: run the full K_B drift (compute_V) within
    the marginal group (gen_lk, data_lk, gen_lk).  This gives the same coverage
    guarantee as base drifting but conditioned on each factor's partition.

    Why this fixes the compact-blob failure: the previous soft/hard WTA used
    row-softmax for V+ and global K_B for V-.  These never balance — the
    equilibrium is a collapsed blob at the data centroid.  K_B jointly normalises
    over [gen_c, data_c], so V+ and V- share the same denominator and V=0 iff
    gen_c ~ data_c (full distribution, not just centroid).

    Data assignment: soft (softmax over centroid distances, scaled by assign_temp).
    With L=1 the marginals are single categories; sums to standard K_B WTA.

    V = (1/L) * sum_l  sum_k  compute_V(gen_lk, data_lk, gen_lk)

    Args:
        gen:         Generated samples (G, D)
        pos:         Data samples (P, D)
        labels:      Integer factor assignments (G, L)
        K:           Categories per factor (same for all)
        temps:       Kernel temperatures (T,)
        assign_temp: Soft-assignment temperature multiplier (× drift temp)

    Returns:
        V:                    Drift field (T, G, D)
        data_labels_combined: Argmax cell index per data point (P,), for metrics
        norms:                Dict with vpos_rms, vneg_rms
    """
    L = labels.shape[1]
    T = temps.shape[0]
    G, D = gen.shape
    device = gen.device

    V_total = torch.zeros(T, G, D, device=device)
    V_pos_acc = torch.zeros(T, G, D, device=device)
    V_neg_acc = torch.zeros(T, G, D, device=device)
    data_labels_per_factor: list[torch.Tensor] = []

    for fl in range(L):
        labels_l = labels[:, fl]  # (G,)

        # Marginal centroids for factor l
        centroids_l = torch.zeros(K, D, device=device)
        fallback = gen.mean(0)
        for k in range(K):
            mask = labels_l == k
            centroids_l[k] = gen[mask].mean(0) if mask.any() else fallback

        # Soft assignment: (T, P, K) — temperature-scaled
        dist_to_centroids = torch.cdist(pos, centroids_l)  # (P, K)
        soft_weights = torch.softmax(
            -dist_to_centroids.unsqueeze(0) / (assign_temp * temps[:, None, None]),
            dim=2,
        )  # (T, P, K)
        # Hard-assign data to categories via argmax (centroids were soft-computed above)
        data_labels_l = soft_weights[0].argmax(dim=1)  # (P,)
        data_labels_per_factor.append(data_labels_l)  # for metrics

        for k in range(K):
            gen_mask = labels_l == k
            if not gen_mask.any():
                continue
            gen_c = gen[gen_mask]  # (G_c, D)
            data_mask = data_labels_l == k
            pos_c = pos[data_mask] if data_mask.any() else pos

            # Full K_B drifting within this group — V=0 iff gen_c ~ pos_c
            V_c, V_pos_c, V_neg_c = compute_V(gen_c, pos_c, gen_c, temps)
            V_total[:, gen_mask] += V_c / L
            V_pos_acc[:, gen_mask] += V_pos_c / L
            V_neg_acc[:, gen_mask] += V_neg_c / L

    # Combined label: mixed-radix encoding
    data_labels_combined = data_labels_per_factor[0].clone()
    for fl in range(1, L):
        data_labels_combined = data_labels_combined * K + data_labels_per_factor[fl]

    return (
        V_total,
        data_labels_combined,
        {"vpos_rms": _sum_rms(V_pos_acc), "vneg_rms": _sum_rms(V_neg_acc)},
    )


def compute_drift_cohesion_factorial(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    temps: torch.Tensor,
    cohesion_strength: float = 0.1,
    separation_strength: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Per-factor marginal cohesion for L independent categorical factors.

    Base K_B drift (ensures coverage) + per-factor marginal cohesion (ensures
    compactness along each factor's axis).

    For each factor l:
        V_same_l: kernel-weighted attraction to same-c_l centroid
        V_diff_l: kernel-weighted repulsion from diff-c_l centroid

    V_total = V_base + (cohesion_strength/L) * sum_l V_same_l
                     - (separation_strength/L) * sum_l V_diff_l

    Why per-factor (not joint) cohesion:
    - Preserves factorial structure: c1 and c2 organize different variation axes.
    - Joint cohesion would make K^L independent clusters, losing independence.
    - Per-factor: c1=0 particles cluster along the c1 axis regardless of c2,
      so the c1 categorical identifies a compact "slice" of the data manifold.

    V=0 equilibrium: cohesion breaks the exact V=0 property (V_same ≠ 0 when
    gen_l is spread across data_l).  Treat cohesion as a weak compactness prior;
    K_B term dominates at small cohesion_strength.

    Args:
        gen:                  Generated samples (G, D)
        pos:                  Data samples (P, D)
        labels:               Integer factor assignments (G, L) — one column per factor
        temps:                Kernel temperatures (T,)
        cohesion_strength:    Attract same-label-l particles (per factor)
        separation_strength:  Repel diff-label-l particles (per factor)

    Returns:
        V:     Drift vectors (T, G, D)
        norms: Dict with vpos_rms, vneg_rms, vcoh_rms
    """
    T = temps.shape[0]
    G = gen.shape[0]
    L = labels.shape[1]

    V_base, base_norms = compute_drift(gen, pos, temps)

    if cohesion_strength == 0.0 and separation_strength == 0.0:
        return V_base, base_norms

    # Gen-gen kernel matrix (computed once, shared across all L factors)
    dist_gg = torch.cdist(gen, gen) + torch.eye(G, device=gen.device) * 1e6  # (G, G)
    kernel_mat = torch.exp(-dist_gg.unsqueeze(0) / temps[:, None, None])  # (T, G, G)
    gen_e = gen.unsqueeze(0).expand(T, -1, -1)  # (T, G, D)

    D = gen.shape[1]
    V_same_acc = torch.zeros(T, G, D, device=gen.device)
    V_diff_acc = torch.zeros(T, G, D, device=gen.device)

    for fl in range(L):
        labels_l = labels[:, fl]  # (G,)
        same_mask = (labels_l.unsqueeze(1) == labels_l.unsqueeze(0)).float()  # (G, G)
        same_mask.fill_diagonal_(0.0)

        if cohesion_strength != 0.0:
            sw = kernel_mat * same_mask.unsqueeze(0)  # (T, G, G)
            sw = sw / sw.sum(dim=2, keepdim=True).clamp_min(1e-12)
            V_same_acc += torch.bmm(sw, gen_e) - gen_e  # (T, G, D)

        if separation_strength != 0.0:
            diff_mask = 1.0 - same_mask
            diff_mask.fill_diagonal_(0.0)
            dw = kernel_mat * diff_mask.unsqueeze(0)
            dw = dw / dw.sum(dim=2, keepdim=True).clamp_min(1e-12)
            V_diff_acc += torch.bmm(dw, gen_e) - gen_e

    coh_term = (cohesion_strength * V_same_acc - separation_strength * V_diff_acc) / L
    norms = {**base_norms, "vcoh_rms": _sum_rms(coh_term)}
    return V_base + coh_term, norms


def compute_drift_conditional(
    gen: torch.Tensor,
    pos: torch.Tensor,
    cond: torch.Tensor,
    temps: torch.Tensor,
    cohesion_strength: float = 0.1,
    separation_strength: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Cohesion drift: base compute_V + intra-particle cohesion/separation.

    V_total = V_base + cohesion_strength * V_same - separation_strength * V_diff
    All terms batched over T temps; gen-gen dist computed once.

    Args:
        gen:                  Generated samples (G, D)
        pos:                  Data samples (P, D)
        cond:                 One-hot conditioning vectors (G, C)
        temps:                Kernel temperatures (T,)
        cohesion_strength:    Attract same-code particles toward centroid
        separation_strength:  Repel diff-code particles from centroid

    Returns:
        V:     Drift vectors (T, G, D)
        norms: Dict with vpos_rms, vneg_rms, vcoh_rms
    """
    T = temps.shape[0]
    V_base, base_norms = compute_drift(gen, pos, temps)

    if cohesion_strength == 0.0 and separation_strength == 0.0:
        return V_base, base_norms

    G = gen.shape[0]
    labels = cond.argmax(dim=-1)

    dist = torch.cdist(gen, gen) + torch.eye(G, device=gen.device) * 1e6  # (G, G)
    kernel_mat = torch.exp(-dist.unsqueeze(0) / temps[:, None, None])  # (T, G, G)

    same_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
    same_mask.fill_diagonal_(0.0)
    gen_e = gen.unsqueeze(0).expand(T, -1, -1)  # (T, G, D)

    if cohesion_strength != 0.0:
        sw = kernel_mat * same_mask.unsqueeze(0)  # (T, G, G)
        sw = sw / sw.sum(dim=2, keepdim=True).clamp_min(1e-12)
        V_same = torch.bmm(sw, gen_e) - gen_e  # (T, G, D)
    else:
        V_same = torch.zeros(T, G, gen.shape[1], device=gen.device)

    if separation_strength != 0.0:
        diff_mask = (labels.unsqueeze(1) != labels.unsqueeze(0)).float()
        dw = kernel_mat * diff_mask.unsqueeze(0)  # (T, G, G)
        dw = dw / dw.sum(dim=2, keepdim=True).clamp_min(1e-12)
        V_diff = torch.bmm(dw, gen_e) - gen_e  # (T, G, D)
    else:
        V_diff = torch.zeros(T, G, gen.shape[1], device=gen.device)

    coh_term = cohesion_strength * V_same - separation_strength * V_diff
    norms = {**base_norms, "vcoh_rms": _sum_rms(coh_term)}
    return V_base + coh_term, norms


def compute_drift_cohesion_residual(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    temps: torch.Tensor,
    cohesion_strength: float = 0.1,
    separation_strength: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Sequential residual cohesion for L independent categorical factors.

    Like cohesion_factorial but each factor operates in the RESIDUAL space
    after removing the effect of all previous factors.  This forces factors
    to organise orthogonal directions of variation (Gram-Schmidt-like).

    Algorithm:
        gen_resid_0 = gen                           (factor 0 sees raw features)
        For l = 0 .. L-1:
            Compute per-c_l centroids in gen_resid_l
            Kernel weights: exp(-||resid_i - resid_j|| / T) * same_mask_l
            V_same_l = kernel-weighted centroid pull in RESIDUAL space
            gen_resid_{l+1} = gen_resid_l - centroid[c_l]   (remove factor l effect)

    The residual only affects the kernel (which particles attract) and the
    displacement direction.  V_same_l lives in original D-space since
    gen_resid is a linear shift of gen.

    V = V_base + (cohesion_strength/L) * sum_l V_same_l

    Args:
        gen:                  Generated samples (G, D)
        pos:                  Data samples (P, D)
        labels:               Integer factor assignments (G, L)
        temps:                Kernel temperatures (T,)
        cohesion_strength:    Attract same-label-l particles (per factor)
        separation_strength:  Repel diff-label-l particles (per factor)

    Returns:
        V:     Drift vectors (T, G, D)
        norms: Dict with vpos_rms, vneg_rms, vcoh_rms
    """
    T = temps.shape[0]
    G, D = gen.shape
    L = labels.shape[1]
    device = gen.device

    V_base, base_norms = compute_drift(gen, pos, temps)

    if cohesion_strength == 0.0 and separation_strength == 0.0:
        return V_base, base_norms

    V_same_acc = torch.zeros(T, G, D, device=device)
    V_diff_acc = torch.zeros(T, G, D, device=device)

    # Sequential residual: each factor removes previous factors' structure
    gen_resid = gen.clone()  # (G, D) — modified in-place across factors

    for fl in range(L):
        labels_l = labels[:, fl]  # (G,)
        K_l = int(labels_l.max().item()) + 1

        # Compute per-category centroids in residual space
        centroids = torch.zeros(K_l, D, device=device)
        for k in range(K_l):
            mask = labels_l == k
            if mask.any():
                centroids[k] = gen_resid[mask].mean(0)

        # Kernel in residual space
        dist_resid = (
            torch.cdist(gen_resid, gen_resid) + torch.eye(G, device=device) * 1e6
        )
        kernel_mat = torch.exp(
            -dist_resid.unsqueeze(0) / temps[:, None, None]
        )  # (T, G, G)
        gen_resid_e = gen_resid.unsqueeze(0).expand(T, -1, -1)  # (T, G, D)

        same_mask = (labels_l.unsqueeze(1) == labels_l.unsqueeze(0)).float()  # (G, G)
        same_mask.fill_diagonal_(0.0)

        if cohesion_strength != 0.0:
            sw = kernel_mat * same_mask.unsqueeze(0)
            sw = sw / sw.sum(dim=2, keepdim=True).clamp_min(1e-12)
            V_same_acc += torch.bmm(sw, gen_resid_e) - gen_resid_e  # (T, G, D)

        if separation_strength != 0.0:
            diff_mask = 1.0 - same_mask
            diff_mask.fill_diagonal_(0.0)
            dw = kernel_mat * diff_mask.unsqueeze(0)
            dw = dw / dw.sum(dim=2, keepdim=True).clamp_min(1e-12)
            V_diff_acc += torch.bmm(dw, gen_resid_e) - gen_resid_e

        # Remove this factor's effect for subsequent factors
        gen_resid = gen_resid - centroids[labels_l]

    coh_term = (cohesion_strength * V_same_acc - separation_strength * V_diff_acc) / L
    norms = {**base_norms, "vcoh_rms": _sum_rms(coh_term)}
    return V_base + coh_term, norms
