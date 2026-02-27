#!/usr/bin/env python
"""Categorical WTA drifting on MNIST: K=10 categories → 10 digit manifolds.

Uses the WTA (winner-take-all) drift mode from toy_cat_stable experiments,
which is the most stable method for large K.

Key design choices for MNIST vs toy 2D:
  1. Flatten images to (B, 784), apply normalize_features so avg_pairwise_dist ≈ sqrt(784)=28
  2. Drift temperature temp=1.0 (calibrated: exp(-28/1) ≈ 6e-13 for cross-mode distances,
     exp(-5/1) ≈ 0.007 for within-mode distances — gives meaningful local attraction)
  3. WTA ownership: centroid distances in normalized pixel space, argmin assignment
  4. ConvDecoder generator: noise_dim=32, cond_dim=10, hidden=256, img_size=28

Evaluation:
  - Generate K×N samples (N per category), visualize as grid
  - Category purity: assign generated images to nearest training image, check label
  - Separation score: inter-centroid / intra-category spread in normalized feature space

Usage:
    uv run python experiments/mnist_cat_wta.py --steps 10000 --device cuda:0
    uv run python experiments/mnist_cat_wta.py --mode compete_auto --steps 10000
"""

from __future__ import annotations

import argparse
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

from dae.data.images import ImageDataSampler  # noqa: E402
from dae.drift.core import compute_drift  # noqa: E402
from dae.models.conv import ConvDecoder  # noqa: E402

# ---------------------------------------------------------------------------
# Drift primitives (same as toy_cat_stable, now in pixel feature space)
# ---------------------------------------------------------------------------


def _laplace_kernel(a: torch.Tensor, b: torch.Tensor, temp: float) -> torch.Tensor:
    return torch.exp(-torch.cdist(a, b) / temp)


def _v_neg_bidir(gen: torch.Tensor, temp: float) -> torch.Tensor:
    """Bidirectional-softmax V- (repulsion from all gen)."""
    G = gen.shape[0]
    dist = torch.cdist(gen, gen) + 1e6 * torch.eye(G, device=gen.device)
    logit = -dist / temp
    A_row = torch.softmax(logit, dim=1)
    A_col = torch.softmax(logit, dim=0)
    A = torch.sqrt(A_row * A_col)
    return A @ gen


def _category_centroids(
    gen: torch.Tensor, labels: torch.Tensor, K: int
) -> torch.Tensor:
    D = gen.shape[1]
    centroids = torch.zeros(K, D, device=gen.device)
    gm = gen.mean(0)
    for c in range(K):
        mask = labels == c
        centroids[c] = gen[mask].mean(0) if mask.any() else gm
    return centroids


def compute_drift_wta(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
) -> torch.Tensor:
    """Hard WTA: each data point assigned to nearest category centroid.

    Works in any feature space — just ensure gen and pos are in the same space
    (e.g., normalized pixel features).
    """
    centroids = _category_centroids(gen, labels, K)

    dist_pos_cent = torch.cdist(pos, centroids)  # (P, K)
    data_labels = dist_pos_cent.argmin(dim=1)  # hard assignment

    V_pos = torch.zeros_like(gen)
    for c in range(K):
        gen_mask = labels == c
        data_mask = data_labels == c
        if not gen_mask.any():
            continue
        gen_c = gen[gen_mask]

        if not data_mask.any():
            # Empty cluster fallback: baseline V+ (attract to nearest data)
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


def compute_drift_compete_auto(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
    own_temp_frac: float = 0.3,
) -> torch.Tensor:
    """Adaptive-temp soft competition (same as toy_cat_stable)."""
    centroids = _category_centroids(gen, labels, K)
    if K > 1:
        cdists = torch.cdist(centroids, centroids)
        cdists.fill_diagonal_(float("inf"))
        min_cdist = cdists.min().clamp(min=1e-4).item()
        own_temp = own_temp_frac * min_cdist
    else:
        own_temp = temp

    dist_pos_cent = torch.cdist(pos, centroids)  # (P, K)
    ownership = F.softmax(-dist_pos_cent / own_temp, dim=1)  # (P, K)

    V_pos = torch.zeros_like(gen)
    for c in range(K):
        mask_c = labels == c
        if not mask_c.any():
            continue
        gen_c = gen[mask_c]
        w_c = ownership[:, c]
        k = _laplace_kernel(gen_c, pos, temp)
        k_w = k * w_c.unsqueeze(0)
        k_w = k_w / k_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_pos[mask_c] = k_w @ pos

    V_neg = _v_neg_bidir(gen, temp)
    return V_pos - V_neg


def compute_drift_cohesion(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    temp: float,
    cohesion_strength: float = 0.5,
    separation_strength: float = 0.0,
) -> torch.Tensor:
    """Proper softmax V base + local kernel cohesion/separation.

    V_same: each gen point attracted toward nearby SAME-label gen (kernel-weighted).
    This preserves manifold geometry — unlike centroid-based WTA, a category spread
    along a manifold stays on it because neighbors are also on it.
    """
    # Proper bidirectional softmax V (replaces _compute_drift_notebook)
    V_base = compute_drift(gen, pos, temp)

    G = gen.shape[0]
    dist = torch.cdist(gen, gen) + torch.eye(G, device=gen.device) * 1e6
    kernel_mat = torch.exp(-dist / temp)

    same_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
    same_mask.fill_diagonal_(0.0)

    # Cohesion: attract toward kernel-weighted mean of nearby same-label gen
    sw = kernel_mat * same_mask
    sw = sw / sw.sum(dim=1, keepdim=True).clamp_min(1e-12)
    V_same = sw @ gen - gen

    V = V_base + cohesion_strength * V_same

    if separation_strength > 0:
        diff_mask = (labels.unsqueeze(1) != labels.unsqueeze(0)).float()
        dw = kernel_mat * diff_mask
        dw = dw / dw.sum(dim=1, keepdim=True).clamp_min(1e-12)
        V_diff = dw @ gen - gen
        V = V - separation_strength * V_diff

    return V


def drifting_loss(gen: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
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

    Gradient flows through centroids → soft assignments → usage → entropy,
    pushing over-used categories away from dominated data clusters.
    """
    centroids = torch.stack(
        [
            gen[labels == c].mean(0) if (labels == c).any() else gen.mean(0)
            for c in range(K)
        ]
    )  # (K, D)
    dist = torch.cdist(pos, centroids)  # (N, K)
    soft_assign = F.softmax(-dist / entropy_temp, dim=1)  # (N, K)
    usage = soft_assign.mean(0)  # (K,)
    return (usage * torch.log(usage + 1e-12)).sum()  # negative entropy


# ---------------------------------------------------------------------------
# Sample code helpers
# ---------------------------------------------------------------------------


def sample_cond(batch_size: int, K: int, device: torch.device) -> tuple:
    labels = torch.randint(0, K, (batch_size,))
    one_hot = F.one_hot(labels, num_classes=K).float().to(device)
    return one_hot, labels.to(device)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------
# Use L2 normalization (unit sphere) as in drifting-model/train.py.
# This bounds pairwise distances to [0, 2] regardless of dimension,
# making temperatures like 0.2 actually meaningful (exp(-1.4/0.2) ≈ 0.001).
# Previous global-std normalization gave distances ~32, making all kernels ~0.


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """Project to unit hypersphere. Pairwise distances ∈ [0, 2]."""
    return F.normalize(x.flatten(start_dim=1), p=2, dim=1)


def compute_V_single(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temp: float,
) -> torch.Tensor:
    """Bidirectional-softmax V with WTA data assignment, single temperature."""
    return compute_drift_wta(gen, pos, labels, K, temp)


def compute_V_multitemp(
    gen: torch.Tensor,
    pos: torch.Tensor,
    labels: torch.Tensor,
    K: int,
    temps: list,
    normalize_each: bool = True,
) -> torch.Tensor:
    """Multi-temperature V, each component normalized before summing (Sec A.6)."""
    V_total = torch.zeros_like(gen)
    for tau in temps:
        V_tau = compute_drift_wta(gen, pos, labels, K, tau)
        if normalize_each:
            v_rms = torch.sqrt(torch.mean(V_tau**2) + 1e-8)
            V_tau = V_tau / v_rms
        V_total = V_total + V_tau
    return V_total


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(
    mode: str = "wta",
    steps: int = 10000,
    batch: int = 2048,
    noise_dim: int = 32,
    K: int = 10,
    temp: float = 0.2,
    temps: list = None,  # multi-temperature; if set, overrides temp
    own_temp_frac: float = 0.3,
    entropy_weight: float = 0.0,
    entropy_temp: float = 0.5,
    lr: float = 1e-3,
    seed: int = 42,
    device_str: str = "cuda:0",
    log_every: int = 1000,
    data_root: str = "./data",
) -> dict:
    torch.manual_seed(seed)
    device = torch.device(device_str)

    print("Loading MNIST...", flush=True)
    img_size = (
        32  # ConvDecoder requires power-of-2 (28//8=3→24×24 wrong, 32//8=4→32×32 ✓)
    )
    sampler = ImageDataSampler(
        "mnist", img_size=img_size, data_root=data_root, device=device
    )

    model = ConvDecoder(
        noise_dim=noise_dim,
        cond_dim=K,
        hidden_dim=256,
        out_channels=1,
        img_size=img_size,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Resolve temperatures
    _temps = temps if temps is not None else [temp]
    print(f"Feature normalization: L2 (unit sphere), temps={_temps}", flush=True)

    losses = []

    for step in range(steps):
        model.train()

        x_data = sampler.sample(batch)
        z_cond, labels = sample_cond(batch, K, device)
        z_noise = torch.randn(batch, noise_dim, device=device)
        x_gen = model(z_noise, z_cond)

        # L2-normalize to unit sphere (pairwise distances ∈ [0,2], temp=0.2 is meaningful)
        feat_gen = l2_normalize(x_gen)
        with torch.no_grad():
            feat_data = l2_normalize(x_data)

        with torch.no_grad():
            if len(_temps) == 1:
                if mode == "wta":
                    V = compute_drift_wta(
                        feat_gen.detach(), feat_data, labels, K, _temps[0]
                    )
                elif mode == "compete_auto":
                    V = compute_drift_compete_auto(
                        feat_gen.detach(),
                        feat_data,
                        labels,
                        K,
                        _temps[0],
                        own_temp_frac,
                    )
                elif mode == "cohesion":
                    V = compute_drift_cohesion(
                        feat_gen.detach(), feat_data, labels, _temps[0]
                    )
                else:
                    raise ValueError(f"Unknown mode: {mode}")
            else:
                # Multi-temperature with normalize_each (Sec A.6)
                V = compute_V_multitemp(
                    feat_gen.detach(), feat_data, labels, K, _temps, normalize_each=True
                )

        loss = drifting_loss(feat_gen, V)
        if entropy_weight > 0:
            loss = loss + entropy_weight * entropy_balance_loss(
                feat_gen, feat_data, labels, K, entropy_temp
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if step % log_every == 0 or step == steps - 1:
            print(
                f"  [mnist/{mode}/K={K}/s={seed}] {step:>6d}  loss={loss.item():.3e}",
                flush=True,
            )

    # Generate final samples
    model.eval()
    with torch.no_grad():
        # 10 samples per category
        z_cond_v, labels_v = sample_cond(K * 10, K, device)
        # Ensure balanced: exactly 10 per category
        per_cat_labels = torch.arange(K, device=device).repeat_interleave(10)
        per_cat_cond = F.one_hot(per_cat_labels, num_classes=K).float()
        z_noise_v = torch.randn(K * 10, noise_dim, device=device)
        x_viz = model(z_noise_v, per_cat_cond).cpu()

        # Also generate for separation score
        z_cond_s, labels_s = sample_cond(K * 50, K, device)
        z_noise_s = torch.randn(K * 50, noise_dim, device=device)
        x_sep = model(z_noise_s, z_cond_s)
        feat_sep = l2_normalize(x_sep).cpu().numpy()
        labels_sep = labels_s.cpu().numpy()

    return {
        "x_viz": x_viz.numpy(),
        "feat_sep": feat_sep,
        "labels_sep": labels_sep,
        "losses": losses,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def separation_score(feat: np.ndarray, labels: np.ndarray, K: int) -> float:
    centroids = np.array([feat[labels == c].mean(0) for c in range(K)])
    dists = []
    for i in range(K):
        for j in range(i + 1, K):
            dists.append(np.linalg.norm(centroids[i] - centroids[j]))
    inter = np.mean(dists) if dists else 0.0
    spreads = [feat[labels == c].std() for c in range(K) if (labels == c).sum() > 1]
    intra = np.mean(spreads) if spreads else 1.0
    return inter / (intra + 1e-8)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def visualize_mnist(x_viz: np.ndarray, K: int, losses: list, title: str, path: str):
    """Grid of K rows × 10 cols showing generated images per category."""
    fig, axes = plt.subplots(K, 10, figsize=(10, K))
    axes = np.array(axes).reshape(K, 10)  # ensure 2D even for K=1
    for c in range(K):
        for n in range(10):
            idx = c * 10 + n
            ax = axes[c, n]
            img = x_viz[idx, 0]  # (28, 28)
            ax.imshow(img, cmap="gray", vmin=-1, vmax=1)
            ax.axis("off")
        axes[c, 0].set_ylabel(f"cat {c}", fontsize=7, rotation=0, labelpad=20)

    plt.suptitle(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}", flush=True)

    # Loss curve
    fig2, ax2 = plt.subplots(figsize=(8, 3))
    ax2.semilogy(losses)
    ax2.set_xlabel("step")
    ax2.set_ylabel("loss")
    ax2.set_title(f"Training loss — {title}")
    loss_path = path.replace(".png", "_loss.png")
    fig2.savefig(loss_path, dpi=80, bbox_inches="tight")
    plt.close(fig2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", default="wta", choices=["wta", "compete_auto", "cohesion"]
    )
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--temp", type=float, default=0.2)
    parser.add_argument(
        "--temps",
        type=float,
        nargs="+",
        default=None,
        help="Multi-temperature list, e.g. --temps 0.05 0.1 0.2. Overrides --temp.",
    )
    parser.add_argument("--own-temp-frac", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="outputs/mnist_cat_wta.png")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument(
        "--entropy-weight",
        type=float,
        default=0.0,
        help="Weight for entropy balance loss (0 = disabled). Try 0.1 to fight mode collapse.",
    )
    parser.add_argument(
        "--entropy-temp",
        type=float,
        default=5.0,
        help="Temperature for soft ownership in entropy loss.",
    )
    args = parser.parse_args()

    print(
        f"MNIST categorical drifting: mode={args.mode} K={args.K} steps={args.steps} "
        f"entropy_weight={args.entropy_weight}"
    )
    result = train(
        mode=args.mode,
        steps=args.steps,
        batch=args.batch,
        K=args.K,
        temp=args.temp,
        temps=args.temps,
        own_temp_frac=args.own_temp_frac,
        entropy_weight=args.entropy_weight,
        entropy_temp=args.entropy_temp,
        lr=args.lr,
        seed=args.seed,
        device_str=args.device,
        data_root=args.data_root,
    )

    score = separation_score(result["feat_sep"], result["labels_sep"], args.K)
    print(f"\nSeparation score: {score:.3f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    title = f"MNIST WTA K={args.K} seed={args.seed} S={score:.2f}"
    visualize_mnist(result["x_viz"], args.K, result["losses"], title, str(out))
    print("Done.")


if __name__ == "__main__":
    main()
