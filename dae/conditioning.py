"""Categorical conditioning: sample codes, compute masks, extract labels."""

import torch
import torch.nn.functional as F


class CategoricalConditioner:
    """Manage N independent categorical variables, each with K classes.

    Codes are represented as concatenated one-hot vectors: (B, N*K).
    """

    def __init__(self, n_categoricals: int = 1, n_classes: int = 2):
        self.n_categoricals = n_categoricals
        self.n_classes = n_classes
        self.cond_dim = n_categoricals * n_classes

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample random one-hot codes (B, N*K). Generated on CPU then moved to device
        to match the notebook's random stream (torch.randint on CPU → .to(device))."""
        parts = []
        for _ in range(self.n_categoricals):
            indices = torch.randint(
                0, self.n_classes, (batch_size,)
            )  # CPU, matches notebook RNG stream
            one_hot = F.one_hot(indices, num_classes=self.n_classes).float()
            parts.append(one_hot)
        return torch.cat(parts, dim=-1).to(device)

    def get_labels(self, z_cond: torch.Tensor) -> torch.Tensor:
        """Extract integer labels (B, N) from concatenated one-hot codes."""
        B = z_cond.shape[0]
        z = z_cond.view(B, self.n_categoricals, self.n_classes)
        return z.argmax(dim=-1)  # (B, N)

    def same_mask(self, z_cond: torch.Tensor, categorical_idx: int) -> torch.Tensor:
        """Boolean mask (B, B): True where samples share the same code for categorical_idx."""
        labels = self.get_labels(z_cond)[:, categorical_idx]  # (B,)
        return labels.unsqueeze(1) == labels.unsqueeze(0)
