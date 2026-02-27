#!/usr/bin/env python
"""MNIST generation with DriftDiT-Small + unsupervised categorical drifting.

Uses the exact drifting-model/ infrastructure (Algorithm 2, multi-temp, L2-norm)
with different strategies for unsupervised category discovery.

Modes:
  supervised  -- oracle upper bound (true MNIST digit labels)
  wta         -- WTA hard k-means assignment (main unsupervised approach)
  compete     -- soft centroid-distance ownership

Usage:
    uv run python experiments/mnist_dit.py --mode supervised --K 10 --steps 20000
    uv run python experiments/mnist_dit.py --mode wta --K 10 --steps 20000
    uv run python experiments/mnist_dit.py --mode wta --K 10 --steps 20000 --seed 7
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
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
DM_DIR = ROOT / "drifting-model"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DM_DIR))

from drifting import compute_V_multi_temperature, normalize_drift  # noqa: E402
from model import DriftDiT_Small, DriftDiT_Tiny  # noqa: E402

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_mnist(
    img_size: int = 32,
    data_root: str = "./data",
    device: torch.device = torch.device("cpu"),
):
    """Load all MNIST training images + labels onto device."""
    transform = T.Compose([T.Resize(img_size), T.ToTensor(), T.Normalize([0.5], [0.5])])
    ds = torchvision.datasets.MNIST(
        data_root, train=True, download=True, transform=transform
    )
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False, num_workers=2)
    images, labels = next(iter(loader))
    return images.to(device), labels.to(device)


class PerClassSampler:
    """Cache all MNIST images per class for efficient per-class sampling."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        self.buckets = {}
        for c in labels.unique():
            self.buckets[c.item()] = images[labels == c]

    def sample(self, label: int, n: int) -> torch.Tensor:
        bucket = self.buckets[label]
        idx = torch.randint(len(bucket), (n,), device=bucket.device)
        return bucket[idx]

    def sample_batch(
        self, n_per_class: int, K: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample n_per_class images for each of K classes."""
        xs, ls = [], []
        for c in range(K):
            xs.append(self.sample(c, n_per_class))
            ls.append(
                torch.full((n_per_class,), c, device=xs[-1].device, dtype=torch.long)
            )
        return torch.cat(xs), torch.cat(ls)


class UnlabelledSampler:
    """Infinite cyclic sampler that discards labels (for unsupervised mode)."""

    def __init__(self, images: torch.Tensor):
        self.images = images

    def sample(self, n: int) -> torch.Tensor:
        idx = torch.randint(len(self.images), (n,), device=self.images.device)
        return self.images[idx]


# ---------------------------------------------------------------------------
# Drifting helpers (wrap drifting-model primitives)
# ---------------------------------------------------------------------------

TEMPS = [0.02, 0.05, 0.2]


def _l2(x: torch.Tensor) -> torch.Tensor:
    """Flatten and L2-normalise to unit sphere."""
    return F.normalize(x.flatten(1), p=2, dim=1)


def _centroids(
    feat_gen: torch.Tensor, labels_gen: torch.Tensor, K: int
) -> torch.Tensor:
    """Compute per-category mean in L2-normalised space."""
    D = feat_gen.shape[1]
    device = feat_gen.device
    C = torch.zeros(K, D, device=device)
    fallback = feat_gen.mean(0)
    for c in range(K):
        m = labels_gen == c
        C[c] = feat_gen[m].mean(0) if m.any() else fallback
    return C


def _wta_labels(feat_data: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Hard WTA: assign each data point to nearest centroid."""
    return torch.cdist(feat_data, centroids).argmin(dim=1)


def _soft_labels(
    feat_data: torch.Tensor, centroids: torch.Tensor, temp: float = 0.1
) -> torch.Tensor:
    """Soft ownership: softmax of negative centroid distances."""
    return F.softmax(-torch.cdist(feat_data, centroids) / temp, dim=1)


def compute_loss_per_class(
    feat_gen: torch.Tensor,
    labels_gen: torch.Tensor,
    feat_pos_list: list[
        tuple[torch.Tensor, torch.Tensor]
    ],  # list of (feat, label) pairs
    K: int,
    temps: list[float] = TEMPS,
) -> torch.Tensor:
    """Compute drifting loss per class and average.

    feat_gen, labels_gen: normalised generated features + their category assignments
    feat_pos_list: list of (feat_pos_c, c) for each class
    """
    total_loss = torch.tensor(0.0, device=feat_gen.device, requires_grad=True)
    count = 0

    for feat_pos_c, c in feat_pos_list:
        mask = labels_gen == c
        if not mask.any() or len(feat_pos_c) == 0:
            continue

        gen_c = feat_gen[mask]  # already L2-normalised
        neg_c = gen_c  # self-negatives (Algorithm 1)
        pos_c = F.normalize(feat_pos_c.flatten(1), p=2, dim=1)

        # Multi-temp V (Sec A.6)
        V = compute_V_multi_temperature(
            gen_c, pos_c, neg_c, temps, mask_self=True, normalize_each=True
        )
        V = normalize_drift(V)

        target = (gen_c + V).detach()
        loss_c = F.mse_loss(gen_c, target)
        total_loss = total_loss + loss_c
        count += 1

    if count == 0:
        return torch.tensor(0.0, device=feat_gen.device, requires_grad=True)
    return total_loss / count


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(
    mode: str = "wta",
    K: int = 10,
    steps: int = 20000,
    batch_gen: int = 320,  # 32 per class × K=10
    n_pos_per_class: int = 32,
    alpha_min: float = 1.0,
    alpha_max: float = 3.0,
    lr: float = 2e-4,
    ema_decay: float = 0.999,
    seed: int = 42,
    device_str: str = "cuda:0",
    log_every: int = 1000,
    data_root: str = "./data",
    arch: str = "small",
) -> dict:
    torch.manual_seed(seed)
    device = torch.device(device_str)

    # Data
    print("Loading MNIST...", flush=True)
    all_images, all_labels = load_mnist(img_size=32, data_root=data_root, device=device)

    if mode == "supervised":
        data_sampler = PerClassSampler(all_images, all_labels)
    else:
        data_sampler = UnlabelledSampler(all_images)

    # Model
    ModelCls = DriftDiT_Small if arch == "small" else DriftDiT_Tiny
    model = ModelCls(img_size=32, in_channels=1, num_classes=K).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # EMA
    import copy

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"DriftDiT-{arch}: {n_params:.1f}M params  mode={mode}  K={K}", flush=True)
    print(f"Temps={TEMPS}  batch_gen={batch_gen}  n_pos={n_pos_per_class}", flush=True)

    losses = []

    for step in range(steps):
        model.train()
        optimizer.zero_grad()

        # ---- Generate ----
        labels_gen = torch.randint(0, K, (batch_gen,), device=device)
        x_noise = torch.randn(batch_gen, 1, 32, 32, device=device)
        alpha = (
            torch.rand(batch_gen, device=device) * (alpha_max - alpha_min) + alpha_min
        )
        x_gen = model(x_noise, labels_gen, alpha)  # (B, 1, 32, 32)

        feat_gen = _l2(x_gen)  # (B, 1024) on unit sphere

        # ---- Assign data to classes ----
        if mode == "supervised":
            # Oracle: use true MNIST labels
            pos_list = []
            for c in range(K):
                x_pos_c = data_sampler.sample(c, n_pos_per_class)
                pos_list.append((x_pos_c, c))

        elif mode == "wta":
            # WTA: assign real data to nearest category centroid
            with torch.no_grad():
                centroids = _centroids(feat_gen.detach(), labels_gen, K)
                x_data = data_sampler.sample(batch_gen)
                feat_data = _l2(x_data)
                data_labels = _wta_labels(feat_data, centroids)

            pos_list = []
            for c in range(K):
                mask_c = data_labels == c
                if mask_c.any():
                    pos_list.append((x_data[mask_c], c))

        elif mode == "compete":
            # Soft ownership: each data point fractionally assigned to all classes
            with torch.no_grad():
                centroids = _centroids(feat_gen.detach(), labels_gen, K)
                x_data = data_sampler.sample(batch_gen)
                feat_data = _l2(x_data)
                ownership = _soft_labels(feat_data, centroids)  # (P, K)

            # For each class, sample with replacement weighted by ownership
            pos_list = []
            for c in range(K):
                w = ownership[:, c]
                if w.sum() < 1e-8:
                    continue
                idx = torch.multinomial(w, n_pos_per_class, replacement=True)
                pos_list.append((x_data[idx], c))

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # ---- Compute loss ----
        loss = compute_loss_per_class(feat_gen, labels_gen, pos_list, K)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        # EMA update
        with torch.no_grad():
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.data.mul_(ema_decay).add_(mp.data, alpha=1.0 - ema_decay)

        losses.append(loss.item())
        if step % log_every == 0 or step == steps - 1:
            print(
                f"  [{mode}/K={K}/s={seed}] {step:>6d}  loss={loss.item():.3e}",
                flush=True,
            )

    # ---- Generate final samples (10 per category) ----
    ema_model.eval()
    with torch.no_grad():
        per_cat_labels = torch.arange(K, device=device).repeat_interleave(10)
        x_noise_v = torch.randn(K * 10, 1, 32, 32, device=device)
        alpha_v = torch.ones(K * 10, device=device) * 1.0
        x_viz = ema_model(x_noise_v, per_cat_labels, alpha_v).cpu()  # (K*10, 1, 32, 32)

        # Separation score
        z_sep_labels = torch.arange(K, device=device).repeat_interleave(50)
        x_noise_s = torch.randn(K * 50, 1, 32, 32, device=device)
        alpha_s = torch.ones(K * 50, device=device) * 1.0
        x_sep = ema_model(x_noise_s, z_sep_labels, alpha_s)
        feat_sep = _l2(x_sep).cpu().numpy()
        labels_sep = z_sep_labels.cpu().numpy()

    return {
        "x_viz": x_viz.numpy(),
        "feat_sep": feat_sep,
        "labels_sep": labels_sep,
        "losses": losses,
    }


# ---------------------------------------------------------------------------
# Visualisation & evaluation
# ---------------------------------------------------------------------------


def separation_score(feats: np.ndarray, labels: np.ndarray) -> float:
    K = len(np.unique(labels))
    if K < 2:
        return 0.0
    centroids = np.stack([feats[labels == c].mean(0) for c in range(K)])
    inter = np.mean(
        [
            np.linalg.norm(centroids[i] - centroids[j])
            for i in range(K)
            for j in range(K)
            if i != j
        ]
    )
    intra = np.mean([np.std(feats[labels == c]) for c in range(K)])
    return float(inter / (intra + 1e-8))


def save_output(result: dict, K: int, mode: str, seed: int, out_path: str):
    x_viz = result["x_viz"]  # (K*10, 1, 32, 32)
    score = separation_score(result["feat_sep"], result["labels_sep"])
    print(f"Separation score: {score:.3f}")

    fig, axes = plt.subplots(K, 10, figsize=(20, 2 * K))
    axes = np.array(axes).reshape(K, 10)
    fig.suptitle(f"MNIST DriftDiT-{mode.upper()} K={K} seed={seed} S={score:.2f}")
    for c in range(K):
        for n in range(10):
            img = x_viz[c * 10 + n, 0]
            img = (img + 1) / 2  # [-1,1] -> [0,1]
            axes[c, n].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[c, n].axis("off")
        axes[c, 0].set_ylabel(f"cat {c}", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", default="wta", choices=["supervised", "wta", "compete"]
    )
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-gen", type=int, default=320, dest="batch_gen")
    parser.add_argument("--n-pos", type=int, default=32, dest="n_pos")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arch", default="small", choices=["tiny", "small"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--data-root", default="./data", dest="data_root")
    args = parser.parse_args()

    out_path = (
        args.output or f"outputs/mnist_dit_{args.mode}_K{args.K}_s{args.seed}.png"
    )
    Path("outputs").mkdir(exist_ok=True)

    print(
        f"MNIST DriftDiT: mode={args.mode} K={args.K} steps={args.steps} arch={args.arch}",
        flush=True,
    )

    result = train(
        mode=args.mode,
        K=args.K,
        steps=args.steps,
        batch_gen=args.batch_gen,
        n_pos_per_class=args.n_pos,
        lr=args.lr,
        seed=args.seed,
        device_str=args.device,
        data_root=args.data_root,
        arch=args.arch,
    )

    save_output(result, args.K, args.mode, args.seed, out_path)
    print("Done.")


if __name__ == "__main__":
    main()
