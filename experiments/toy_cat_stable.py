#!/usr/bin/env python
"""Categorical drifting: stable manifold latching in toy settings.

Six modes for categorical-to-manifold assignment:

  baseline      - bidirectional-softmax drifting, category is just MLP input (no enforcing)
  compete       - soft competition: V+ weighted by centroid-proximity ownership (fixed temp)
  anneal        - same as compete but ownership temperature anneals high→low
  wta           - hard winner-take-all: each data point hard-assigned to nearest centroid
  compete_auto  - adaptive own_temp = frac × min_centroid_dist → WTA-like when centroids
                  close (good for large K), soft boundary when far (good for stability)
  wta_fallback  - WTA + empty cluster fix: categories with no data get baseline V+

Key fix vs old notebooks: uses proper bidirectional-softmax V- (not raw-exp kernel).

Observations from v1:
  - baseline fails (S≈0.1-0.4): categories collapse, bidirectional-softmax V near zero
  - compete fails for K=8: all centroids near origin → ownership near-uniform → no signal
  - wta works for K=2 (S=2.64±0.01) and K=8 (S=3.14±0.31) but checkerboard unstable
  - anneal stable for checkerboard (S=2.19±0.06) but fails K=8 (S=0.09±0.10)

Root cause of compete failure for large K:
    When K centroids are all near [0,0], softmax(-dist/own_temp) is near 1/K for all K.
    WTA's argmin, by contrast, creates hard Voronoi cells even from tiny centroid differences
    → immediate categorical differentiation regardless of centroid spacing.

Root cause of wta checkerboard instability:
    Symmetric 2×2 mode layout + random axis-aligned centroid init → two categories each
    claim two modes, leaving other two empty.  Empty clusters have V=0 (no data) so they
    never recover — the degenerate assignment is a stable fixed point.

compete_auto fix:
    own_temp = own_temp_frac × min(pairwise_centroid_dist) → automatically WTA-like when
    centroids are close (early training) and soft when far (later).  Fixes large K.

wta_fallback fix:
    Empty category → use baseline V+ (attracted toward nearest data, ignoring assignment).
    This gives gradient signal to escape empty-cluster trap.

Usage:
    uv run python experiments/toy_cat_stable.py --mode compete_auto --dataset all
    uv run python experiments/toy_cat_stable.py --mode all --dataset all --seeds 42 123 7
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dae.data.toy import ToyDataSampler  # noqa: E402

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class CondMLP(nn.Module):
    def __init__(
        self, noise_dim: int, cond_dim: int, hidden: int = 256, out_dim: int = 2
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z_noise: torch.Tensor, z_cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_noise, z_cond], dim=-1))


# ---------------------------------------------------------------------------
# Core drift primitives
# ---------------------------------------------------------------------------


def _laplace_kernel(a: torch.Tensor, b: torch.Tensor, temp: float) -> torch.Tensor:
    """Unnormalized Laplace kernel exp(-||a_i - b_j|| / temp).  Shape: (|a|, |b|)."""
    return torch.exp(-torch.cdist(a, b) / temp)


def _v_neg_bidir(gen: torch.Tensor, temp: float) -> torch.Tensor:
    """V- via bidirectional softmax (repulsion from all other gen samples).

    Uses column-softmax normalization to prevent one gen cluster from dominating.
    Returns: (G, D) — V- field, subtract from V+ to get total V.
    """
    G = gen.shape[0]
    dist_neg = torch.cdist(gen, gen) + 1e6 * torch.eye(G, device=gen.device)
    logit = -dist_neg / temp
    A_row = torch.softmax(logit, dim=1)
    A_col = torch.softmax(logit, dim=0)
    A = torch.sqrt(A_row * A_col)
    return A @ gen  # (G, D) column-balanced weighted centroid


def _category_centroids(
    gen: torch.Tensor, labels: torch.Tensor, K: int
) -> torch.Tensor:
    """Per-category centroid; falls back to global mean for empty categories."""
    D = gen.shape[1]
    centroids = torch.zeros(K, D, device=gen.device)
    global_mean = gen.mean(0)
    for c in range(K):
        mask = labels == c
        centroids[c] = gen[mask].mean(0) if mask.any() else global_mean
    return centroids


# ---------------------------------------------------------------------------
# Drift modes
# ---------------------------------------------------------------------------


def compute_drift_baseline(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float,
) -> torch.Tensor:
    """Algorithm 2 (bidirectional softmax): standard drifting, no categorical awareness.

    The category label is just an MLP input — V is computed treating all gen samples
    identically regardless of label.  The equilibrium V=0 is p_gen = p_data.
    """
    G = gen.shape[0]
    dist_pos = torch.cdist(gen, pos)
    dist_neg = torch.cdist(gen, gen) + 1e6 * torch.eye(G, device=gen.device)

    logit = torch.cat([-dist_pos / temp, -dist_neg / temp], dim=1)
    A_row = torch.softmax(logit, dim=1)
    A_col = torch.softmax(logit, dim=0)
    A = torch.sqrt(A_row * A_col)

    A_pos = A[:, : pos.shape[0]]
    A_neg = A[:, pos.shape[0] :]
    W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)
    W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)
    return W_pos @ pos - W_neg @ gen


def compute_drift_compete(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
    own_temp: float,
) -> torch.Tensor:
    """Soft competition: each data point probabilistically owned by the nearest category.

    Ownership w[j, c] = softmax(-dist(pos_j, centroid_c) / own_temp).

    V+ for category c uses data weighted by w[:, c] → data near other categories
    contribute very little.  This creates a self-reinforcing commitment mechanism.
    V- is identical to baseline (bidirectional softmax repulsion from all gen).

    Equilibrium: category c attracts only data it owns → p_gen_c = p_data|owned_by_c.
    """
    centroids = _category_centroids(gen, labels, K)

    # Soft ownership: (P, K), sums to 1 over categories for each data point
    dist_pos_cent = torch.cdist(pos, centroids)  # (P, K)
    ownership = F.softmax(-dist_pos_cent / own_temp, dim=1)  # (P, K)

    # Ownership-weighted V+
    V_pos = torch.zeros_like(gen)
    for c in range(K):
        mask_c = labels == c
        if not mask_c.any():
            continue
        gen_c = gen[mask_c]  # (G_c, D)
        w_c = ownership[:, c]  # (P,) ownership of data by category c

        k = _laplace_kernel(gen_c, pos, temp)  # (G_c, P)
        k_w = k * w_c.unsqueeze(0)  # (G_c, P) weighted by ownership
        k_w = k_w / k_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_pos[mask_c] = k_w @ pos  # (G_c, D) ownership-weighted data centroid

    V_neg = _v_neg_bidir(gen, temp)
    return V_pos - V_neg


def compute_drift_wta(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
) -> torch.Tensor:
    """Hard winner-take-all: each data point hard-assigned to nearest category centroid.

    V+ for category c uses only data assigned to c (argmin over centroid distances).
    V- same as baseline.

    More decisive than soft competition but more sensitive to early-training centroid
    positions (when centroids haven't separated yet, assignments are noisy).
    """
    centroids = _category_centroids(gen, labels, K)

    dist_pos_cent = torch.cdist(pos, centroids)  # (P, K)
    data_labels = dist_pos_cent.argmin(dim=1)  # (P,) hard assignment

    V_pos = torch.zeros_like(gen)
    for c in range(K):
        gen_mask = labels == c
        data_mask = data_labels == c
        if not gen_mask.any() or not data_mask.any():
            continue
        gen_c = gen[gen_mask]  # (G_c, D)
        pos_c = pos[data_mask]  # (P_c, D)

        k = _laplace_kernel(gen_c, pos_c, temp)  # (G_c, P_c)
        k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_pos[gen_mask] = k @ pos_c

    V_neg = _v_neg_bidir(gen, temp)
    return V_pos - V_neg


def compute_drift_compete_auto(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
    own_temp_frac: float = 0.3,
) -> torch.Tensor:
    """Adaptive-temperature soft competition.

    own_temp = own_temp_frac × min(pairwise centroid distances).

    This behaves like WTA when centroids are close (early training, own_temp → 0 → argmin)
    and gives soft boundaries when centroids are far (later training, own_temp grows).

    Fixes the K=8 failure of compete (fixed own_temp=0.3):
      - Early training: centroids within 0.05 of each other → own_temp=0.015 → essentially WTA
        → hard categorical differentiation even from tiny centroid differences
      - Late training: centroids 2 units apart → own_temp=0.6 → soft at boundaries
        → smoother optimization landscape than hard WTA

    Empty cluster fallback: categories with effectively no ownership get baseline V+.
    """
    centroids = _category_centroids(gen, labels, K)

    # Adaptive own_temp based on current centroid spacing
    if K > 1:
        cdists = torch.cdist(centroids, centroids)
        cdists.fill_diagonal_(float("inf"))
        min_cdist = cdists.min().clamp(min=1e-4).item()
        own_temp = own_temp_frac * min_cdist
    else:
        own_temp = temp

    # Soft ownership (soft WTA when own_temp is small)
    dist_pos_cent = torch.cdist(pos, centroids)  # (P, K)
    ownership = F.softmax(-dist_pos_cent / own_temp, dim=1)  # (P, K)

    V_pos = torch.zeros_like(gen)
    for c in range(K):
        mask_c = labels == c
        if not mask_c.any():
            continue
        gen_c = gen[mask_c]
        w_c = ownership[:, c]  # (P,)

        # Empty cluster fallback: if this category claims <5% of expected data, use baseline V+
        effective_coverage = w_c.sum().item() / pos.shape[0]
        if effective_coverage < 0.5 / K:
            # Fallback: baseline V+ (attract toward nearest data, ignore assignment)
            k = _laplace_kernel(gen_c, pos, temp)
            k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)
            V_pos[mask_c] = k @ pos
        else:
            k = _laplace_kernel(gen_c, pos, temp)
            k_w = k * w_c.unsqueeze(0)
            k_w = k_w / k_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            V_pos[mask_c] = k_w @ pos

    V_neg = _v_neg_bidir(gen, temp)
    return V_pos - V_neg


def compute_drift_wta_fallback(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
) -> torch.Tensor:
    """WTA with empty-cluster fallback.

    Same as WTA but when a category has no data assigned (empty Voronoi cell),
    it uses baseline V+ (attract toward nearest data ignoring assignment) instead of
    skipping (which would leave V_pos=0 and the category frozen with no gradient).

    Rationale: the empty cluster problem causes one of the K categories to get stuck
    in a degenerate state.  The fallback gives it a gradient to move toward any data,
    allowing it to find an unclaimed mode.

    Note: this does NOT fully fix the stable degenerate fixed point where two categories
    each cover two modes (as in symmetric checkerboard) — see compete_auto for that.
    """
    centroids = _category_centroids(gen, labels, K)

    dist_pos_cent = torch.cdist(pos, centroids)  # (P, K)
    data_labels = dist_pos_cent.argmin(dim=1)  # (P,) hard assignment

    V_pos = torch.zeros_like(gen)
    for c in range(K):
        gen_mask = labels == c
        data_mask = data_labels == c
        if not gen_mask.any():
            continue
        gen_c = gen[gen_mask]

        if not data_mask.any():
            # Empty cluster fallback: attract toward nearest data (baseline V+)
            k = _laplace_kernel(gen_c, pos, temp)
            k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)
            V_pos[gen_mask] = k @ pos
        else:
            pos_c = pos[data_mask]
            k = _laplace_kernel(gen_c, pos_c, temp)
            k = k / k.sum(dim=1, keepdim=True).clamp_min(1e-12)
            V_pos[gen_mask] = k @ pos_c

    V_neg = _v_neg_bidir(gen, temp)
    return V_pos - V_neg


# ---------------------------------------------------------------------------
# Drifting loss + entropy balance
# ---------------------------------------------------------------------------


def drifting_loss(gen: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """E[||V||²] via stop-gradient target.  gen moves in direction V."""
    target = (gen + V).detach()
    return F.mse_loss(gen, target)


def entropy_balance_loss(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    entropy_temp: float,
) -> torch.Tensor:
    """Maximize entropy of category data ownership to prevent mode collapse.

    Computes soft ownership of data points by each category centroid, measures
    how uniformly data is distributed across categories, and penalizes skew.

    Gradient flows: loss → usage → soft_assign → centroid distances → centroids → gen.
    Over-used categories: gradient pushes their centroids away from dominated data clusters.
    Under-used categories: gradient pulls them toward uncovered data regions.

    Returns scalar (minimize = maximize entropy = encourage uniform category usage).
    """
    # Differentiable centroids — gradient flows back to gen
    centroids = torch.stack(
        [
            gen[labels == c].mean(0) if (labels == c).any() else gen.mean(0)
            for c in range(K)
        ]
    )  # (K, D)

    # Soft assignment: how much does each data point "belong to" each centroid
    dist = torch.cdist(pos, centroids)  # (N, K)
    soft_assign = F.softmax(-dist / entropy_temp, dim=1)  # (N, K), rows sum to 1

    # Per-category usage: average fraction of data owned
    usage = soft_assign.mean(0)  # (K,), sums to 1

    # Negative entropy (minimize this = maximize entropy)
    return (usage * torch.log(usage + 1e-12)).sum()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def sample_cond(
    batch_size: int,
    K: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform categorical codes.  Returns (one_hot (B, K), labels (B,))."""
    labels = torch.randint(0, K, (batch_size,))
    one_hot = F.one_hot(labels, num_classes=K).float().to(device)
    return one_hot, labels.to(device)


def run(
    mode: str,
    dataset: str,
    K: int,
    steps: int = 3000,
    batch: int = 2048,
    noise_dim: int = 16,
    lr: float = 1e-3,
    temp: float = 0.05,
    own_temp: float = 0.3,
    own_temp_start: float = 2.0,
    own_temp_end: float = 0.1,
    entropy_weight: float = 0.0,
    entropy_temp: float = 0.5,
    seed: int = 42,
    device_str: str = "cpu",
    log_every: int = 1000,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(device_str)
    sampler = ToyDataSampler(dataset, device)
    model = CondMLP(noise_dim=noise_dim, cond_dim=K, hidden=256, out_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses: list[float] = []

    for step in range(steps):
        model.train()
        pos = sampler.sample(batch)
        z_cond, labels = sample_cond(batch, K, device)
        z_noise = torch.randn(batch, noise_dim, device=device)
        gen = model(z_noise, z_cond)

        with torch.no_grad():
            if mode == "baseline":
                V = compute_drift_baseline(gen, pos, temp)
            elif mode == "compete":
                V = compute_drift_compete(gen, pos, labels, K, temp, own_temp)
            elif mode == "wta":
                V = compute_drift_wta(gen, pos, labels, K, temp)
            elif mode == "anneal":
                t = step / max(steps - 1, 1)
                ot = own_temp_start * (own_temp_end / own_temp_start) ** t
                V = compute_drift_compete(gen, pos, labels, K, temp, ot)
            elif mode == "compete_auto":
                V = compute_drift_compete_auto(gen, pos, labels, K, temp, own_temp)
            elif mode == "wta_fallback":
                V = compute_drift_wta_fallback(gen, pos, labels, K, temp)
            else:
                raise ValueError(f"Unknown mode: {mode}")

        loss = drifting_loss(gen, V)
        if entropy_weight > 0:
            loss = loss + entropy_weight * entropy_balance_loss(
                gen, pos, labels, K, entropy_temp
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if step % log_every == 0 or step == steps - 1:
            print(
                f"  [{mode}/{dataset}/K={K}/s={seed}] {step:>5d}  loss={loss.item():.3e}",
                flush=True,
            )

    # Final visualization samples
    model.eval()
    with torch.no_grad():
        z_cond_v, labels_v = sample_cond(2000, K, device)
        z_noise_v = torch.randn(2000, noise_dim, device=device)
        gen_v = model(z_noise_v, z_cond_v)

    return {
        "gen": gen_v.cpu().numpy(),
        "labels": labels_v.cpu().numpy(),
        "losses": losses,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def separation_score(
    gen: np.ndarray,
    labels: np.ndarray,
    K: int,
) -> float:
    """Category separation: mean pairwise centroid distance (normalized by spread).

    Higher = categories are further apart relative to their intra-category spread.
    """
    centroids = np.array([gen[labels == c].mean(0) for c in range(K)])
    # Pairwise centroid distances
    dists = []
    for i in range(K):
        for j in range(i + 1, K):
            dists.append(np.linalg.norm(centroids[i] - centroids[j]))
    inter = np.mean(dists) if dists else 0.0

    # Intra-category spread
    spreads = []
    for c in range(K):
        pts = gen[labels == c]
        if len(pts) > 1:
            spreads.append(pts.std())
    intra = np.mean(spreads) if spreads else 1.0

    return inter / (intra + 1e-8)


# ---------------------------------------------------------------------------
# Visualize
# ---------------------------------------------------------------------------

COLORS = [
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
    "#f781bf",
    "#999999",
]


def plot_result(ax: plt.Axes, result: dict, data_pts: np.ndarray, title: str) -> None:
    ax.scatter(data_pts[:, 0], data_pts[:, 1], c="lightgray", s=4, alpha=0.4, zorder=1)
    gen, labels = result["gen"], result["labels"]
    K = labels.max() + 1
    for c in range(K):
        mask = labels == c
        ax.scatter(
            gen[mask, 0],
            gen[mask, 1],
            c=COLORS[c % len(COLORS)],
            s=5,
            alpha=0.7,
            zorder=2,
        )
    sep = separation_score(gen, labels, K)
    ax.set_title(f"{title}\nS={sep:.2f}", fontsize=8)
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DATASETS = {
    "two_moons": 2,
    "checkerboard": 4,
    "four_circles": 4,
    "eight_gaussians": 8,
}
MODES = ["baseline", "compete", "wta", "anneal", "compete_auto", "wta_fallback"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Categorical drifting: stable manifold latching"
    )
    parser.add_argument("--mode", default="all", choices=MODES + ["all"])
    parser.add_argument("--dataset", default="all", choices=list(DATASETS) + ["all"])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7])
    parser.add_argument(
        "--temp", type=float, default=0.05, help="Drift kernel temperature"
    )
    parser.add_argument(
        "--own-temp",
        type=float,
        default=0.3,
        help="Ownership temperature for compete mode",
    )
    parser.add_argument(
        "--own-temp-start",
        type=float,
        default=2.0,
        help="Initial ownership temp for anneal mode",
    )
    parser.add_argument(
        "--own-temp-end",
        type=float,
        default=0.1,
        help="Final ownership temp for anneal mode",
    )
    parser.add_argument(
        "--entropy-weight",
        type=float,
        default=0.0,
        help="Weight for entropy balance loss (0 = disabled). Try 0.1 to prevent mode collapse.",
    )
    parser.add_argument(
        "--entropy-temp",
        type=float,
        default=0.5,
        help="Temperature for soft ownership in entropy loss (higher = softer assignments).",
    )
    parser.add_argument("--output", default="outputs/toy_cat_stable.png")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    modes = MODES if args.mode == "all" else [args.mode]
    datasets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]

    # --- Run ---
    all_results: dict[tuple, list[dict]] = {}
    for ds in datasets:
        K = DATASETS[ds]
        sampler = ToyDataSampler(ds)
        data_pts = sampler.sample(2000).numpy()

        for m in modes:
            seed_results = []
            for s in args.seeds:
                print(f"\n=== mode={m}  dataset={ds}  K={K}  seed={s} ===")
                r = run(
                    mode=m,
                    dataset=ds,
                    K=K,
                    steps=args.steps,
                    batch=args.batch,
                    temp=args.temp,
                    own_temp=args.own_temp,
                    own_temp_start=args.own_temp_start,
                    own_temp_end=args.own_temp_end,
                    entropy_weight=args.entropy_weight,
                    entropy_temp=args.entropy_temp,
                    seed=s,
                    device_str=args.device,
                )
                seed_results.append(r)
            all_results[(ds, m)] = seed_results

    # --- Visualize: rows = (dataset × seed), cols = modes ---
    n_seeds = len(args.seeds)
    n_rows = len(datasets) * n_seeds
    n_cols = len(modes)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes[np.newaxis, :]
    elif n_cols == 1:
        axes = axes[:, np.newaxis]

    for di, ds in enumerate(datasets):
        K = DATASETS[ds]
        sampler = ToyDataSampler(ds)
        data_pts = sampler.sample(2000).numpy()

        for si, s in enumerate(args.seeds):
            row = di * n_seeds + si
            for mi, m in enumerate(modes):
                ax = axes[row, mi]
                r = all_results[(ds, m)][si]
                title = f"{m} / {ds} s={s}"
                plot_result(ax, r, data_pts, title)

    plt.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"\nSaved: {out}")

    # --- Summary table ---
    print("\n=== Separation score (mean ± std across seeds) ===")
    print(f"{'mode':<12} {'dataset':<22} {'score':>10}")
    print("-" * 48)
    for ds in datasets:
        K = DATASETS[ds]
        for m in modes:
            scores = [
                separation_score(r["gen"], r["labels"], K) for r in all_results[(ds, m)]
            ]
            print(f"{m:<12} {ds:<22} {np.mean(scores):>8.2f} ± {np.std(scores):.2f}")
        print()


if __name__ == "__main__":
    main()
