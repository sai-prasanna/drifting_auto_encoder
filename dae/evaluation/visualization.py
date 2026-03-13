"""Visualization: toy scatter plots, image grids, wandb logging."""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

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
    """Scatter plot colored by categorical labels, data in black.

    For L=1: single subplot colored by the one categorical.
    For L>1: one subplot per factor + one for joint (c0*K+c1) label.
    """
    model.eval()
    cpf = conditioner.classes_per_factor
    L = conditioner.n_categoricals

    gt = data_sampler.sample(n_vis).cpu().numpy()

    z_noise = torch.randn(n_vis, noise_dim, device=device)
    z_cond = conditioner.sample(n_vis, device)
    with torch.no_grad():
        samples = model(z_noise, z_cond).cpu().numpy()

    all_labels = conditioner.get_labels(z_cond.cpu()).numpy()  # (N, L)

    # Per-factor colormaps: diverging for K=2, categorical for K>2
    _BINARY_CMAPS = ["PiYG", "coolwarm", "PuOr", "BrBG"]
    _MULTI_CMAPS = ["tab10", "tab20", "Set3", "Paired"]

    def _cmap_for(fl: int, K: int) -> str:
        if K <= 2:
            return _BINARY_CMAPS[fl % len(_BINARY_CMAPS)]
        return _MULTI_CMAPS[fl % len(_MULTI_CMAPS)]

    if L == 1:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(gt[:, 0], gt[:, 1], s=2, alpha=0.2, c="black")
        ax.scatter(
            samples[:, 0],
            samples[:, 1],
            s=2,
            alpha=0.4,
            c=all_labels[:, 0],
            cmap=_cmap_for(0, cpf[0]),
            vmin=0,
            vmax=max(1, cpf[0] - 1),
        )
        ax.set_title(f"Step {step}")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        fig, axes = plt.subplots(1, L, figsize=(5 * L, 5))
        if L == 1:
            axes = [axes]
        for fl in range(L):
            ax = axes[fl]
            ax.scatter(gt[:, 0], gt[:, 1], s=2, alpha=0.2, c="black")
            cmap = _cmap_for(fl, cpf[fl])
            ax.scatter(
                samples[:, 0],
                samples[:, 1],
                s=2,
                alpha=0.4,
                c=all_labels[:, fl],
                cmap=cmap,
                vmin=0,
                vmax=max(1, cpf[fl] - 1),
            )
            ax.set_title(f"Step {step} — c{fl} (K={cpf[fl]})")
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    return fig


def _sample_noise_viz(
    n: int,
    d: int,
    noise_dist: str,
    device: torch.device,
    noise_scale: list[float] | None = None,
) -> torch.Tensor:
    if noise_dist == "uniform":
        z = torch.rand(n, d, device=device) * 6 - 3
    else:
        z = torch.randn(n, d, device=device)
    if noise_scale:
        z = z * torch.tensor(noise_scale, device=device)
    return z


def visualize_toy_latent(
    model: nn.Module,
    data_sampler,
    conditioner: CategoricalConditioner,
    noise_dim: int,
    device: torch.device,
    step: int,
    n_vis: int = 2048,
    n_curve: int = 500,
    noise_dist: str = "normal",
    noise_scale: list[float] | None = None,
) -> plt.Figure:
    """Visualize d-dim latent → 2D output.

    Top row: d scatter plots, each colored by z_i.
    Bottom row: d traversal curves (sweep z_i, others=0).
    """
    model.eval()
    cond_dim = conditioner.cond_dim
    d = noise_dim
    scales = noise_scale if noise_scale else [1.0] * d

    gt = data_sampler.sample(n_vis).cpu().numpy()

    # --- Random samples ---
    z_noise = _sample_noise_viz(n_vis, d, noise_dist, device, noise_scale)
    z_cond = torch.ones(n_vis, cond_dim, device=device)
    with torch.no_grad():
        samples = model(z_noise, z_cond).cpu().numpy()
    z_cpu = z_noise.cpu().numpy()

    # Layout: 2 rows × d cols
    fig, axes = plt.subplots(2, d, figsize=(5 * d, 10), squeeze=False)

    # --- Top row: scatter colored by each z_i ---
    for dim_i in range(d):
        ax = axes[0, dim_i]
        ax.scatter(gt[:, 0], gt[:, 1], s=2, alpha=0.15, c="black")
        vr = 3 * scales[dim_i]
        sc = ax.scatter(
            samples[:, 0],
            samples[:, 1],
            s=4,
            alpha=0.5,
            c=z_cpu[:, dim_i],
            cmap="coolwarm",
            vmin=-vr,
            vmax=vr,
        )
        s_str = f" (σ={scales[dim_i]})" if scales[dim_i] != 1.0 else ""
        fig.colorbar(sc, ax=ax, label=f"z{dim_i}{s_str}", shrink=0.8)
        title = f"Step {step} — z{dim_i}{s_str}" if dim_i == 0 else f"z{dim_i}{s_str}"
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # --- Bottom row: traversal per dim (sweep z_i, others=0) ---
    n_pts = n_curve

    for dim_i in range(d):
        ax = axes[1, dim_i]
        ax.scatter(gt[:, 0], gt[:, 1], s=2, alpha=0.15, c="black")

        sweep_range = 3 * scales[dim_i]
        z_sweep = torch.linspace(-sweep_range, sweep_range, n_pts, device=device)
        z_in = torch.zeros(n_pts, d, device=device)
        z_in[:, dim_i] = z_sweep
        z_c = torch.ones(n_pts, cond_dim, device=device)
        with torch.no_grad():
            curve = model(z_in, z_c).cpu().numpy()
        z_vals = z_sweep.cpu().numpy()

        # Colored line
        points = curve.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(
            segments,
            cmap="coolwarm",
            norm=plt.Normalize(-sweep_range, sweep_range),
            alpha=0.8,
        )
        lc.set_array(z_vals[:-1])
        lc.set_linewidth(2)
        ax.add_collection(lc)
        ax.scatter(
            curve[:, 0],
            curve[:, 1],
            s=6,
            c=z_vals,
            cmap="coolwarm",
            vmin=-sweep_range,
            vmax=sweep_range,
            zorder=5,
        )
        s_str = f" (σ={scales[dim_i]})" if scales[dim_i] != 1.0 else ""
        ax.set_title(f"Traverse z{dim_i}{s_str}")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.autoscale_view()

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
    n_classes = conditioner.classes_per_factor[0]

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


def visualize_image_latent_traversal(
    model: nn.Module,
    conditioner: CategoricalConditioner,
    noise_dim: int,
    device: torch.device,
    step: int,
    n_steps: int = 11,
    noise_scale: list[float] | None = None,
) -> plt.Figure:
    """Traversal grid: d rows x n_steps columns.

    Each row sweeps one z_i from -3*sigma_i to +3*sigma_i while others=0.
    Shows which visual factor each latent dimension controls.
    """
    model.eval()
    d = noise_dim
    scales = noise_scale if noise_scale else [1.0] * d
    cond_dim = conditioner.cond_dim

    all_images = []
    for dim_i in range(d):
        sweep_range = 3.0 * scales[dim_i]
        z_vals = torch.linspace(-sweep_range, sweep_range, n_steps, device=device)
        z_in = torch.zeros(n_steps, d, device=device)
        z_in[:, dim_i] = z_vals
        z_c = torch.ones(n_steps, cond_dim, device=device)
        with torch.no_grad():
            imgs = model(z_in, z_c).cpu()
        all_images.append(imgs)

    all_images = torch.cat(all_images, dim=0)  # (d * n_steps, C, H, W)
    grid = make_image_grid(all_images, nrow=n_steps, padding=1)

    fig, ax = plt.subplots(figsize=(n_steps * 1.2, d * 1.2))
    if grid.ndim == 2:
        ax.imshow(grid, cmap="gray")
    else:
        ax.imshow(grid)

    # Label rows
    img_h = all_images.shape[2] + 1  # height + padding
    for dim_i in range(d):
        y = 1 + dim_i * img_h + img_h // 2
        s_str = f" (s={scales[dim_i]})" if scales[dim_i] != 1.0 else ""
        ax.text(-2, y, f"z{dim_i}{s_str}", ha="right", va="center", fontsize=8)

    ax.set_title(f"Step {step} — latent traversals")
    ax.axis("off")
    return fig


def visualize_image_latent_grid(
    model: nn.Module,
    conditioner: CategoricalConditioner,
    noise_dim: int,
    device: torch.device,
    step: int,
    grid_size: int = 20,
    z_range: float = 3.0,
    noise_scale: list[float] | None = None,
    noise_dist: str = "normal",
) -> plt.Figure:
    """Decode a uniform 2D grid over z₀×z₁ (others=0) into images.

    Produces a grid_size × grid_size atlas showing how the 2D latent
    space maps to generated images. Axes are z₀ (horizontal) and z₁ (vertical).
    Per-axis range: uniform → exact training support ±3·scale[i]; normal → ±3σ.
    """
    model.eval()
    cond_dim = conditioner.cond_dim

    def _axis_range(dim_idx: int) -> float:
        # uniform: exact support [-3·s, 3·s]; normal: ±3σ — same formula
        scale = (
            noise_scale[dim_idx]
            if (noise_scale and dim_idx < len(noise_scale))
            else 1.0
        )
        return z_range * scale

    r0, r1 = _axis_range(0), _axis_range(1)
    z0 = torch.linspace(-r0, r0, grid_size)
    z1 = torch.linspace(-r1, r1, grid_size)
    # grid: z1 top-to-bottom (rows), z0 left-to-right (cols)
    grid_z1, grid_z0 = torch.meshgrid(z1.flip(0), z0, indexing="ij")
    z_in = torch.zeros(grid_size * grid_size, noise_dim, device=device)
    z_in[:, 0] = grid_z0.reshape(-1).to(device)
    if noise_dim >= 2:
        z_in[:, 1] = grid_z1.reshape(-1).to(device)
    z_c = torch.ones(grid_size * grid_size, cond_dim, device=device)

    with torch.no_grad():
        images = model(z_in, z_c).cpu()

    grid = make_image_grid(images, nrow=grid_size, padding=1)

    fig, ax = plt.subplots(figsize=(12, 12))
    if grid.ndim == 2:
        ax.imshow(grid, cmap="gray")
    else:
        ax.imshow(grid)
    ax.set_title(
        f"Step {step} — 2D latent atlas  z₀∈[{-r0:.2g},{r0:.2g}] ↔  z₁∈[{-r1:.2g},{r1:.2g}] ↕"
    )
    ax.axis("off")
    return fig
