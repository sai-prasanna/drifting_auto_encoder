"""Evaluation metrics: kernel stats, disentanglement proxies, FID."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _extract_labels(
    z_cond: torch.Tensor, classes_per_factor: list[int]
) -> torch.Tensor:
    """Extract integer labels (B, L) from variable-K concatenated one-hot codes."""
    labels = []
    offset = 0
    for K_l in classes_per_factor:
        chunk = z_cond[:, offset : offset + K_l]
        labels.append(chunk.argmax(dim=-1))
        offset += K_l
    return torch.stack(labels, dim=-1)  # (B, L)


def categorical_usage_entropy(
    z_cond: torch.Tensor,
    classes_per_factor: list[int],
) -> list[float]:
    """Per-categorical usage entropy (mode collapse detector).

    Returns one entropy value per categorical. Max entropy = log(K_l).
    """
    labels = _extract_labels(z_cond, classes_per_factor)
    entropies = []
    for i, K_l in enumerate(classes_per_factor):
        counts = torch.bincount(labels[:, i], minlength=K_l).float()
        probs = counts / counts.sum()
        probs = probs.clamp_min(1e-12)
        entropies.append(-(probs * probs.log()).sum().item())
    return entropies


def code_conditioned_variance_ratio(
    x_gen: torch.Tensor,
    z_cond: torch.Tensor,
    classes_per_factor: list[int],
) -> list[float]:
    """Per-categorical variance ratio: var(group means) / total var.

    Higher means more disentangled (categorical explains more variance).
    """
    feat = x_gen.flatten(start_dim=1)
    labels = _extract_labels(z_cond, classes_per_factor)
    total_var = feat.var(dim=0).mean().item()

    ratios = []
    for i, K_l in enumerate(classes_per_factor):
        group_means = []
        for k in range(K_l):
            mask = labels[:, i] == k
            if mask.sum() > 1:
                group_means.append(feat[mask].mean(dim=0))
        if len(group_means) > 1:
            gm = torch.stack(group_means)
            between_var = gm.var(dim=0).mean().item()
            ratios.append(between_var / (total_var + 1e-8))
        else:
            ratios.append(0.0)
    return ratios


def separation_score(feats: torch.Tensor, labels: torch.Tensor) -> float:
    """Inter-centroid distance / mean intra-category spread (higher = better separated)."""
    K = int(labels.max().item()) + 1
    if K < 2:
        return 0.0
    feats_np = feats.float().cpu().numpy() if isinstance(feats, torch.Tensor) else feats
    labels_np = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else labels

    import numpy as np

    centroids = np.stack([feats_np[labels_np == c].mean(0) for c in range(K)])
    inter = np.mean(
        [
            np.linalg.norm(centroids[i] - centroids[j])
            for i in range(K)
            for j in range(K)
            if i != j
        ]
    )
    intra = np.mean(
        [feats_np[labels_np == c].std() for c in range(K) if (labels_np == c).sum() > 1]
    )
    return float(inter / (intra + 1e-8))


def cluster_nmi(pred_labels: torch.Tensor, true_labels: torch.Tensor) -> float:
    """Normalised Mutual Information between predicted and ground-truth labels."""
    try:
        from sklearn.metrics import normalized_mutual_info_score

        return float(
            normalized_mutual_info_score(
                true_labels.cpu().numpy(),
                pred_labels.cpu().numpy(),
                average_method="arithmetic",
            )
        )
    except ImportError:
        return float("nan")


def intra_class_l2(
    x_gen: torch.Tensor, labels: torch.Tensor, K: int, max_per_class: int = 256
) -> dict[str, float]:
    """Mean pairwise L2 distance within each class (collapse detector).

    Low values indicate within-class collapse. Subsamples to max_per_class for speed.
    """
    feat = x_gen.flatten(start_dim=1)
    info: dict[str, float] = {}
    vals = []
    for c in range(K):
        mask = labels == c
        if mask.sum() < 2:
            info[f"intra_l2_class{c}"] = 0.0
            continue
        fc = feat[mask]
        if fc.shape[0] > max_per_class:
            perm = torch.randperm(fc.shape[0], device=fc.device)[:max_per_class]
            fc = fc[perm]
        dists = torch.cdist(fc, fc)
        # Mean of upper triangle
        n = fc.shape[0]
        mean_dist = dists.sum() / max(n * (n - 1), 1)
        info[f"intra_l2_class{c}"] = mean_dist.item()
        vals.append(mean_dist.item())
    info["intra_l2_mean"] = sum(vals) / len(vals) if vals else 0.0
    return info


def data_assignment_entropy(data_labels: torch.Tensor, K: int) -> float:
    """Entropy of WTA Voronoi assignment over K categories.

    Max entropy = log(K). Low entropy means degenerate assignment.
    """
    counts = torch.bincount(data_labels.long(), minlength=K).float()
    probs = counts / counts.sum()
    probs = probs.clamp_min(1e-12)
    return -(probs * probs.log()).sum().item()


def compute_fid(
    real_images: torch.Tensor,
    gen_images: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """FID between real and generated images via torchmetrics.

    Handles grayscale->RGB conversion and resizing to 299x299.
    Returns nan if torchmetrics is not available.
    """
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError:
        return float("nan")

    fid_metric = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

    def _prepare(imgs: torch.Tensor) -> torch.Tensor:
        """Convert to float32 [0,1] RGB and resize to 299x299."""
        # Denormalize from [-1,1] to [0,1]
        imgs = (imgs + 1.0) / 2.0
        imgs = imgs.clamp(0.0, 1.0)
        # Grayscale -> RGB
        if imgs.shape[1] == 1:
            imgs = imgs.repeat(1, 3, 1, 1)
        # Resize to 299x299
        if imgs.shape[-1] != 299 or imgs.shape[-2] != 299:
            imgs = F.interpolate(
                imgs, size=(299, 299), mode="bilinear", align_corners=False
            )
        return imgs

    # Process in batches to avoid OOM
    for i in range(0, real_images.shape[0], batch_size):
        batch = _prepare(real_images[i : i + batch_size]).to(device)
        fid_metric.update(batch, real=True)

    for i in range(0, gen_images.shape[0], batch_size):
        batch = _prepare(gen_images[i : i + batch_size]).to(device)
        fid_metric.update(batch, real=False)

    return fid_metric.compute().item()


def silhouette_score_metric(
    feats: torch.Tensor, labels: torch.Tensor, max_samples: int = 2048
) -> float:
    """Mean silhouette coefficient for clustering quality.

    s(i) = (b(i) - a(i)) / max(a(i), b(i))
      a(i) = mean intra-cluster distance
      b(i) = mean distance to nearest other cluster

    Range: [-1, 1], higher = better separated clusters.
    Subsamples to max_samples for speed on large batches.
    Returns nan if K < 2.
    """
    K = int(labels.max().item()) + 1
    if K < 2:
        return float("nan")

    feats = feats.float()
    labels = labels.long()

    if feats.shape[0] > max_samples:
        idx = torch.randperm(feats.shape[0], device=feats.device)[:max_samples]
        feats = feats[idx]
        labels = labels[idx]

    N = feats.shape[0]
    dists = torch.cdist(feats, feats)  # (N, N)

    # One-hot: (N, K)
    label_oh = torch.zeros(N, K, device=feats.device)
    label_oh.scatter_(1, labels.unsqueeze(1), 1.0)

    # class_counts[i, c] = n_c - 1 if labels[i]==c, else n_c
    # → correct denominator for a (exclude self) and b (include all)
    class_counts = label_oh.sum(0, keepdim=True) - label_oh  # (N, K)

    # dist_sum[i, c] = sum of distances from i to all points with label c
    # (includes dist[i,i]=0 for same class, harmless)
    dist_sum = dists @ label_oh  # (N, K)

    # a(i): mean intra-cluster distance
    own_count = class_counts.gather(1, labels.unsqueeze(1)).squeeze(1)  # (N,)
    own_sum = dist_sum.gather(1, labels.unsqueeze(1)).squeeze(1)  # (N,)
    a = own_sum / (own_count + 1e-8)  # (N,)

    # b(i): min mean distance to any other cluster
    inter_mean = dist_sum / (class_counts + 1e-8)  # (N, K)
    inter_mean[label_oh.bool()] = float("inf")  # mask own cluster
    # mask empty clusters
    empty = label_oh.sum(0) == 0  # (K,)
    inter_mean[:, empty] = float("inf")
    b, _ = inter_mean.min(dim=1)  # (N,)

    # skip isolated points (own_count == 0)
    valid = own_count > 0
    if not valid.any():
        return float("nan")

    max_ab = torch.max(a[valid], b[valid])
    s = (b[valid] - a[valid]) / (max_ab + 1e-8)
    return s.mean().item()


def chamfer_distance(
    gen: torch.Tensor, data: torch.Tensor, max_samples: int = 2048
) -> dict[str, float]:
    """Chamfer distance between gen and data point clouds.

    Returns:
        chamfer_gen2data: mean min-dist from gen to data (quality)
        chamfer_data2gen: mean min-dist from data to gen (coverage)
        chamfer: mean of both
    """
    if gen.shape[0] > max_samples:
        gen = gen[torch.randperm(gen.shape[0])[:max_samples]]
    if data.shape[0] > max_samples:
        data = data[torch.randperm(data.shape[0])[:max_samples]]
    gen = gen.flatten(1)
    data = data.flatten(1)
    dists = torch.cdist(gen, data)  # (G, P)
    g2d = dists.min(dim=1).values.mean().item()
    d2g = dists.min(dim=0).values.mean().item()
    return {
        "chamfer_gen2data": g2d,
        "chamfer_data2gen": d2g,
        "chamfer": (g2d + d2g) / 2.0,
    }


def compute_metrics(
    x_gen: torch.Tensor,
    x_data: torch.Tensor,
    z_cond: torch.Tensor,
    classes_per_factor: list[int],
    data_labels: torch.Tensor | None = None,
) -> dict:
    """Compute cheap (tier-1) evaluation metrics."""
    info: dict = {}

    # Usage entropy
    ent = categorical_usage_entropy(z_cond, classes_per_factor)
    for i, e in enumerate(ent):
        info[f"usage_entropy_cat{i}"] = e

    # Variance ratio
    vr = code_conditioned_variance_ratio(x_gen, z_cond, classes_per_factor)
    for i, v in enumerate(vr):
        info[f"var_ratio_cat{i}"] = v

    # Intra-class L2 (collapse detector) — only for K > 1
    K0 = classes_per_factor[0]
    if K0 > 1:
        labels = _extract_labels(z_cond, classes_per_factor)
        gen_labels = labels[:, 0]
        il2 = intra_class_l2(x_gen, gen_labels, K0)
        info.update(il2)

    # Data assignment entropy (WTA only)
    if data_labels is not None:
        info["data_assign_entropy"] = data_assignment_entropy(data_labels, K0)

    return info
