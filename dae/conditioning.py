"""Categorical conditioning: sample codes, compute masks, extract labels."""

import torch
import torch.nn.functional as F


class CategoricalConditioner:
    """Manage N independent categorical variables with per-factor K classes.

    Codes are represented as concatenated one-hot vectors: (B, sum(K_l)).
    """

    def __init__(
        self, n_categoricals: int = 1, classes_per_factor: list[int] | None = None
    ):
        self.n_categoricals = n_categoricals
        if classes_per_factor is None:
            classes_per_factor = [2] * n_categoricals
        assert len(classes_per_factor) == n_categoricals
        self.classes_per_factor = classes_per_factor  # e.g. [8, 2]
        self.cond_dim = sum(classes_per_factor)

    @property
    def n_classes(self) -> int:
        """Max K across factors (used by WTA modes that need a single K)."""
        return max(self.classes_per_factor)

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample random one-hot codes (B, sum(K_l))."""
        parts = []
        for K_l in self.classes_per_factor:
            indices = torch.randint(0, K_l, (batch_size,))
            one_hot = F.one_hot(indices, num_classes=K_l).float()
            parts.append(one_hot)
        return torch.cat(parts, dim=-1).to(device)

    def get_labels(self, z_cond: torch.Tensor) -> torch.Tensor:
        """Extract integer labels (B, N) from concatenated one-hot codes."""
        labels = []
        offset = 0
        for K_l in self.classes_per_factor:
            chunk = z_cond[:, offset : offset + K_l]
            labels.append(chunk.argmax(dim=-1))
            offset += K_l
        return torch.stack(labels, dim=-1)  # (B, N)

    def same_mask(self, z_cond: torch.Tensor, categorical_idx: int) -> torch.Tensor:
        """Boolean mask (B, B): True where samples share the same code for categorical_idx."""
        labels = self.get_labels(z_cond)[:, categorical_idx]  # (B,)
        return labels.unsqueeze(1) == labels.unsqueeze(0)
