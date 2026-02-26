"""Warmup LR scheduler.

Ported from drifting-model/utils.py — fully self-contained.
"""

from __future__ import annotations

from typing import Any, Dict

import torch


class WarmupLRScheduler:
    """Linear warmup then constant learning rate."""

    def __init__(
        self, optimizer: torch.optim.Optimizer, warmup_steps: int, base_lr: float
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.base_lr = base_lr
        self.current_step = 0

    def step(self):
        self.current_step += 1
        lr = self.get_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_lr(self) -> float:
        if self.warmup_steps > 0 and self.current_step < self.warmup_steps:
            return self.base_lr * self.current_step / self.warmup_steps
        return self.base_lr

    def state_dict(self) -> Dict[str, Any]:
        return {
            "current_step": self.current_step,
            "warmup_steps": self.warmup_steps,
            "base_lr": self.base_lr,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.current_step = state_dict["current_step"]
        self.warmup_steps = state_dict["warmup_steps"]
        self.base_lr = state_dict["base_lr"]
