"""Visualization: toy scatter plots, image grids, wandb logging."""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..conditioning import CategoricalConditioner


def visualize_toy(
    model: nn.Module,
    data_sampler,
    conditioner: CategoricalConditioner,
    noise_dim: int,
    device: torch.device,
    step: int,
    n_vis: int = 2048,
) -> plt.Figure:
    """Single scatter: generated samples colored by class, data in black.

    Matches the notebook's training-time visualization style.
    """
    model.eval()
    n_classes = conditioner.n_classes

    gt = data_sampler.sample(n_vis).cpu().numpy()

    z_noise = torch.randn(n_vis, noise_dim, device=device)
    z_cond = conditioner.sample(n_vis, device)
    with torch.no_grad():
        samples = model(z_noise, z_cond).cpu().numpy()

    labels = conditioner.get_labels(z_cond.cpu())[:, 0].numpy()

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(gt[:, 0], gt[:, 1], s=2, alpha=0.2, c="black")
    ax.scatter(
        samples[:, 0],
        samples[:, 1],
        s=2,
        alpha=0.4,
        c=labels,
        cmap="tab10",
        vmin=0,
        vmax=max(9, n_classes - 1),
    )
    ax.set_title(f"Step {step}")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def make_image_grid(
    images: torch.Tensor,
    nrow: int = 10,
    padding: int = 2,
    value_range: tuple = (-1, 1),
) -> np.ndarray:
    """Create a grid of images for visualization."""
    images = images.clone()
    low, high = value_range
    images = (images - low) / (high - low)
    images = images.clamp(0, 1)

    n, c, h, w = images.shape
    ncol = (n + nrow - 1) // nrow
    grid_h = ncol * h + (ncol + 1) * padding
    grid_w = nrow * w + (nrow + 1) * padding
    grid = torch.ones(c, grid_h, grid_w)

    idx = 0
    for row in range(ncol):
        for col in range(nrow):
            if idx >= n:
                break
            y = padding + row * (h + padding)
            x = padding + col * (w + padding)
            grid[:, y : y + h, x : x + w] = images[idx]
            idx += 1

    grid = grid.permute(1, 2, 0).numpy()
    if c == 1:
        grid = grid.squeeze(-1)
    return grid


def visualize_images(
    x_gen: torch.Tensor,
    z_cond: torch.Tensor,
    conditioner: CategoricalConditioner,
    step: int,
    samples_per_class: int = 10,
) -> plt.Figure:
    """Image grid organized by first categorical value.

    For K=1 (unconditional): 10x10 grid of random samples.
    For K>1: K rows x samples_per_class columns, one row per class.
    """
    labels = conditioner.get_labels(z_cond)[:, 0]
    n_classes = conditioner.n_classes

    if n_classes == 1:
        # Unconditional: show 10x10 grid
        nrow = 10
        n_show = nrow * nrow
        all_imgs = x_gen[:n_show]
    else:
        # Conditional: one row per class
        nrow = samples_per_class
        organized = []
        for k in range(n_classes):
            mask = labels == k
            class_imgs = x_gen[mask][:samples_per_class]
            if len(class_imgs) < samples_per_class:
                pad = torch.zeros(samples_per_class - len(class_imgs), *x_gen.shape[1:])
                class_imgs = torch.cat([class_imgs, pad], dim=0)
            organized.append(class_imgs)
        all_imgs = torch.cat(organized, dim=0)

    grid = make_image_grid(all_imgs, nrow=nrow)

    fig, ax = plt.subplots(figsize=(10, 10))
    if grid.ndim == 2:
        ax.imshow(grid, cmap="gray")
    else:
        ax.imshow(grid)
    ax.set_title(f"Step {step}")
    ax.axis("off")
    return fig
