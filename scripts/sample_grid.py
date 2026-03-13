#!/usr/bin/env python3
"""Generate a large sample grid from a checkpoint to inspect within-class diversity.

Usage:
    uv run python scripts/sample_grid.py \
        --checkpoint outputs/mnist_wta_conv/checkpoint_050000.pt \
        --config outputs/mnist_wta_conv/config.yaml \
        --n_per_class 64 \
        --out outputs/sample_grids/wta_50k.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dae.conditioning import CategoricalConditioner
from dae.config import load_config
from dae.models import build_model


def make_grid(images, nrow, padding=2):
    images = images.clone()
    images = (images - (-1)) / 2  # [-1,1] -> [0,1]
    images = images.clamp(0, 1)
    n, c, h, w = images.shape
    ncols = nrow
    nrows = (n + ncols - 1) // ncols
    grid_h = nrows * h + (nrows + 1) * padding
    grid_w = ncols * w + (ncols + 1) * padding
    grid = torch.ones(c, grid_h, grid_w)
    idx = 0
    for r in range(nrows):
        for col in range(ncols):
            if idx >= n:
                break
            y = padding + r * (h + padding)
            x = padding + col * (w + padding)
            grid[:, y : y + h, x : x + w] = images[idx]
            idx += 1
    return grid.permute(1, 2, 0).numpy().squeeze()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n_per_class", type=int, default=64)
    parser.add_argument("--out", default="outputs/sample_grids/grid.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(args.config)
    conditioner = CategoricalConditioner(
        cfg.categorical.n_categoricals, cfg.categorical.parse_classes()
    )
    model = build_model(cfg).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    # prefer EMA weights if available
    state = ckpt.get("ema", ckpt.get("model"))
    model.load_state_dict(state)
    model.eval()

    K = conditioner.n_classes
    n = args.n_per_class
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate n samples per class
    all_imgs = []
    with torch.no_grad():
        for k in range(K):
            z_noise = torch.randn(n, cfg.model.noise_dim, device=device)
            # fixed one-hot for class k
            z_cond = torch.zeros(n, K, device=device)
            z_cond[:, k] = 1.0
            imgs = model(z_noise, z_cond).cpu()
            all_imgs.append(imgs)

    # One row per class, n_per_class columns
    nrow = n
    fig, axes = plt.subplots(K, 1, figsize=(n * 0.4, K * 0.4 + 0.3))
    if K == 1:
        axes = [axes]

    for k, (ax, imgs) in enumerate(zip(axes, all_imgs)):
        grid = make_grid(imgs, nrow=nrow, padding=1)
        ax.imshow(
            grid, cmap="gray" if grid.ndim == 2 else None, interpolation="nearest"
        )
        ax.set_ylabel(f"c={k}", fontsize=6, rotation=0, labelpad=18, va="center")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{Path(args.checkpoint).parent.name} — {n} samples/class", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
