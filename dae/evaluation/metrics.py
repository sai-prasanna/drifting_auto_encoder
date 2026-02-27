"""Evaluation metrics: kernel stats, disentanglement proxies."""

from __future__ import annotations

import torch


def categorical_usage_entropy(
    z_cond: torch.Tensor, n_categoricals: int, n_classes: int
) -> list[float]:
    """Per-categorical usage entropy (mode collapse detector).

    Returns one entropy value per categorical. Max entropy = log(n_classes).
    """
    B = z_cond.shape[0]
    labels = z_cond.view(B, n_categoricals, n_classes).argmax(dim=-1)  # (B, N)
    entropies = []
    for i in range(n_categoricals):
        counts = torch.bincount(labels[:, i], minlength=n_classes).float()
        probs = counts / counts.sum()
        probs = probs.clamp_min(1e-12)
        entropies.append(-(probs * probs.log()).sum().item())
    return entropies


def code_conditioned_variance_ratio(
    x_gen: torch.Tensor,
    z_cond: torch.Tensor,
    n_categoricals: int,
    n_classes: int,
) -> list[float]:
    """Per-categorical variance ratio: var(group means) / total var.

    Higher means more disentangled (categorical explains more variance).
    """
    B = x_gen.shape[0]
    feat = x_gen.flatten(start_dim=1)
    labels = z_cond.view(B, n_categoricals, n_classes).argmax(dim=-1)  # (B, N)
    total_var = feat.var(dim=0).mean().item()

    ratios = []
    for i in range(n_categoricals):
        group_means = []
        for k in range(n_classes):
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


def compute_metrics(
    x_gen: torch.Tensor,
    x_data: torch.Tensor,
    z_cond: torch.Tensor,
    n_categoricals: int,
    n_classes: int,
) -> dict:
    """Compute all evaluation metrics."""
    info: dict = {}

    # Usage entropy
    ent = categorical_usage_entropy(z_cond, n_categoricals, n_classes)
    for i, e in enumerate(ent):
        info[f"usage_entropy_cat{i}"] = e

    # Variance ratio
    vr = code_conditioned_variance_ratio(x_gen, z_cond, n_categoricals, n_classes)
    for i, v in enumerate(vr):
        info[f"var_ratio_cat{i}"] = v

    return info
