"""Exponential Moving Average for model parameters.

Ported from drifting-model/utils.py — fully self-contained.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

import torch
import torch.nn as nn


class EMA:
    """Exponential Moving Average for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, model_p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def forward(self, *args, **kwargs):
        return self.shadow(*args, **kwargs)

    def state_dict(self) -> Dict[str, Any]:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.shadow.load_state_dict(state_dict)
