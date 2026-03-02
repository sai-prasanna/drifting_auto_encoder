"""Nine toy 2D distribution samplers with a uniform interface."""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Sampler functions: each returns (n, 2)
# ---------------------------------------------------------------------------


def sample_checkerboard(n: int) -> torch.Tensor:
    b = torch.randint(0, 2, (n,))
    i = torch.randint(0, 2, (n,)) * 2 + b
    j = torch.randint(0, 2, (n,)) * 2 + b
    u, v = torch.rand(n), torch.rand(n)
    pts = torch.stack([i + u, j + v], dim=1) - 2.0
    pts = pts / 2.0 + 0.05 * torch.randn_like(pts)
    return pts / (pts.std(dim=0, keepdim=True) + 1e-8)


def sample_swiss_roll(n: int) -> torch.Tensor:
    u = torch.rand(n)
    t = 0.5 * math.pi + 4.0 * math.pi * u
    pts = torch.stack([t * torch.cos(t), t * torch.sin(t)], dim=1)
    pts = pts / (pts.abs().max() + 1e-8)
    pts = pts + 0.03 * torch.randn_like(pts)
    return pts / (pts.std(dim=0, keepdim=True) + 1e-8)


def sample_pinwheel(n: int) -> torch.Tensor:
    num_classes = 5
    rads = np.linspace(0, 2 * np.pi, num_classes, endpoint=False)
    n_per = n // num_classes
    pts = []
    for k in range(num_classes):
        r = torch.randn(n_per) * 0.3 + 1.0
        theta = torch.randn(n_per) * 0.05 + torch.linspace(0, np.pi, n_per)
        x = r * torch.cos(theta + rads[k])
        y = r * torch.sin(theta + rads[k])
        pts.append(torch.stack([x, y], dim=1))
    pts = torch.cat(pts, dim=0) * 3.0
    return (pts / (pts.std(dim=0, keepdim=True) + 1e-8)).float()


def sample_four_circles(n: int) -> torch.Tensor:
    radii = (1.0, 2.5, 4.0, 5.5)
    n_per = n // len(radii)
    pts = []
    for r in radii:
        a = torch.rand(n_per) * 2 * np.pi
        pts.append(torch.stack([r * torch.cos(a), r * torch.sin(a)], dim=1))
    data = torch.cat(pts, dim=0)
    pts = (data + 0.08 * torch.randn_like(data)).float()
    return pts / (pts.std(dim=0, keepdim=True) + 1e-8)


def sample_two_spirals(n: int) -> torch.Tensor:
    half = n // 2
    t = torch.linspace(0, 3 * np.pi, half)
    r = t / (3 * np.pi) * 5
    x1 = torch.stack([r * torch.cos(t), r * torch.sin(t)], dim=1)
    x2 = torch.stack([-r * torch.cos(t), -r * torch.sin(t)], dim=1)
    data = torch.cat([x1, x2], dim=0)
    pts = (data + 0.1 * torch.randn_like(data)).float()
    return (pts - pts.mean(dim=0)) / (pts.std(dim=0) + 1e-8)


def sample_two_moons(n: int) -> torch.Tensor:
    half = n // 2
    a = torch.linspace(0, np.pi, half)
    outer = torch.stack([torch.cos(a), torch.sin(a)], dim=1)
    inner = torch.stack([1 - torch.cos(a), 1 - torch.sin(a) - 0.5], dim=1)
    data = 3.0 * torch.cat([outer, inner], dim=0)
    pts = (data + 0.05 * torch.randn_like(data)).float()
    return (pts - pts.mean(dim=0)) / (pts.std(dim=0) + 1e-8)


def sample_eight_gaussians(n: int) -> torch.Tensor:
    sq = 1.0 / np.sqrt(2)
    centers = 5.0 * torch.tensor(
        [[1, 0], [-1, 0], [0, 1], [0, -1], [sq, sq], [sq, -sq], [-sq, sq], [-sq, -sq]],
        dtype=torch.float32,
    )
    idx = torch.randint(0, 8, (n,))
    pts = (centers[idx] + 0.25 * torch.randn(n, 2)).float()
    return pts / (pts.std(dim=0, keepdim=True) + 1e-8)


def sample_spirals(n: int) -> torch.Tensor:
    half = n // 2
    theta = torch.sqrt(torch.rand(half)) * 2 * torch.pi
    r_a = 2 * theta + torch.pi
    x_a = torch.stack([torch.cos(theta) * r_a, torch.sin(theta) * r_a], dim=1)
    x_a = x_a + torch.randn(half, 2) * 0.2
    r_b = -2 * theta - torch.pi
    x_b = torch.stack([torch.cos(theta) * r_b, torch.sin(theta) * r_b], dim=1)
    x_b = x_b + torch.randn(half, 2) * 0.2
    data = torch.cat([x_a, x_b], dim=0)
    idx = torch.randperm(data.shape[0])
    pts = data[idx].float()
    return pts / (pts.std(dim=0, keepdim=True) + 1e-8)


def sample_two_eight_gaussians(n: int) -> torch.Tensor:
    """Two offset rings of 8 gaussians each (16 blobs total).

    Same radius (2.0), centers offset by ±4 on x-axis.
    Group A centered at (-4, 0), Group B at (+4, 0).
    """
    sq = 1.0 / np.sqrt(2)
    unit = torch.tensor(
        [[1, 0], [-1, 0], [0, 1], [0, -1], [sq, sq], [sq, -sq], [-sq, sq], [-sq, -sq]],
        dtype=torch.float32,
    )
    radius = 3.0
    group_a = radius * unit + torch.tensor([[-5.0, 0.0]])  # 8 blobs around (-5, 0)
    group_b = radius * unit + torch.tensor([[5.0, 0.0]])  # 8 blobs around (+5, 0)

    centers = torch.cat([group_a, group_b], dim=0)  # (16, 2)
    idx = torch.randint(0, 16, (n,))
    pts = (centers[idx] + 0.2 * torch.randn(n, 2)).float()
    # Global (isotropic) normalization to preserve aspect ratio
    pts = pts - pts.mean(dim=0)
    return pts / (pts.std() + 1e-8)


def sample_four_eight_gaussians(n: int) -> torch.Tensor:
    """Four offset rings of 8 gaussians each (32 blobs total).

    Groups at four corners: (-5,-5), (-5,+5), (+5,-5), (+5,+5).
    Each group is a ring of 8 blobs with radius 2.5.
    Designed for 3D latent: z0=quadrant, z1=angular, z2=fine.
    """
    sq = 1.0 / np.sqrt(2)
    unit = torch.tensor(
        [[1, 0], [-1, 0], [0, 1], [0, -1], [sq, sq], [sq, -sq], [-sq, sq], [-sq, -sq]],
        dtype=torch.float32,
    )
    radius = 2.5
    offsets = torch.tensor([[-5.0, -5.0], [-5.0, 5.0], [5.0, -5.0], [5.0, 5.0]])
    groups = [radius * unit + off.unsqueeze(0) for off in offsets]
    centers = torch.cat(groups, dim=0)  # (32, 2)
    idx = torch.randint(0, 32, (n,))
    pts = (centers[idx] + 0.2 * torch.randn(n, 2)).float()
    # Global (isotropic) normalization to preserve aspect ratio
    pts = pts - pts.mean(dim=0)
    return pts / (pts.std() + 1e-8)


def sample_hierarchical_blobs(n: int) -> torch.Tensor:
    """3-level hierarchical gaussians: 3 macro × 3 meso = 9 leaf blobs.

    Level 1 (coarse):  3 macro-clusters at 120° apart, radius R1=3.0
    Level 2 (medium):  3 sub-clusters per macro at 120° apart, radius R2=0.8
    Level 3 (fine):    Gaussian noise σ=0.08
    """
    R1, R2, sigma = 3.0, 0.8, 0.08

    # Macro-cluster centers (triangle)
    macro_angles = torch.tensor([0, 2 * np.pi / 3, 4 * np.pi / 3])
    macro_centers = R1 * torch.stack(
        [torch.cos(macro_angles), torch.sin(macro_angles)], dim=1
    )

    # Sub-cluster offsets (smaller triangle, rotated per macro for visual clarity)
    sub_angles = torch.tensor([0, 2 * np.pi / 3, 4 * np.pi / 3])
    sub_offsets = R2 * torch.stack(
        [torch.cos(sub_angles), torch.sin(sub_angles)], dim=1
    )

    # 9 leaf centers
    leaf_centers = []
    for mc in macro_centers:
        for so in sub_offsets:
            leaf_centers.append(mc + so)
    leaf_centers = torch.stack(leaf_centers)  # (9, 2)

    # Sample uniformly from leaves
    idx = torch.randint(0, 9, (n,))
    pts = leaf_centers[idx] + sigma * torch.randn(n, 2)
    return pts / (pts.std(dim=0, keepdim=True) + 1e-8)


def sample_bars(n: int, n_bars: int = 2) -> torch.Tensor:
    n_per = n // n_bars
    pts = []
    for i in range(n_bars):
        y = torch.rand(n_per) * 2 - 1
        x = torch.ones(n_per) * (i / n_bars * 2 - 1)
        pts.append(torch.stack([x, y], dim=1))
    data = torch.cat(pts, dim=0)
    pts = (data + 0.05 * torch.randn_like(data)).float()
    return (pts - pts.mean(dim=0)) / (pts.std(dim=0, keepdim=True) + 1e-8)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOY_SAMPLERS: dict[str, callable] = {
    "checkerboard": sample_checkerboard,
    "swiss_roll": sample_swiss_roll,
    "pinwheel": sample_pinwheel,
    "four_circles": sample_four_circles,
    "two_spirals": sample_two_spirals,
    "two_moons": sample_two_moons,
    "eight_gaussians": sample_eight_gaussians,
    "spirals": sample_spirals,
    "bars": sample_bars,
    "two_eight_gaussians": sample_two_eight_gaussians,
    "four_eight_gaussians": sample_four_eight_gaussians,
    "hierarchical_blobs": sample_hierarchical_blobs,
}


# ---------------------------------------------------------------------------
# Uniform wrapper
# ---------------------------------------------------------------------------


class ToyDataSampler:
    """Wraps a toy sampler function into the DataSampler protocol."""

    def __init__(self, name: str, device: torch.device = torch.device("cpu")):
        if name not in TOY_SAMPLERS:
            raise ValueError(
                f"Unknown toy dataset '{name}'. Available: {list(TOY_SAMPLERS.keys())}"
            )
        self.fn = TOY_SAMPLERS[name]
        self.device = device

    def sample(self, n: int) -> torch.Tensor:
        return self.fn(n).to(self.device)
