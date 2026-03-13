#!/usr/bin/env python3
"""CLI entrypoint: uv run python -m dae.train [args]"""

from .conditioning import CategoricalConditioner
from .config import parse_args
from .data import build_data_sampler
from .data.toy import TOY_SAMPLERS
from .drift.loss import UnsupervisedDriftingLoss
from .models import build_model
from .training.trainer import Trainer
from .utils import get_device, set_seed


def main():
    cfg = parse_args()

    device = get_device()
    print(f"Device: {device}")

    # Seed before model init so weights are deterministic (matches notebook behaviour)
    set_seed(cfg.training.seed)

    # Auto-set out_dim for toy datasets
    if cfg.model.arch == "mlp" and cfg.data.dataset in TOY_SAMPLERS:
        cfg.model.out_dim = 2

    # Build components
    data_sampler = build_data_sampler(
        cfg.data.dataset,
        device=device,
        img_size=cfg.data.img_size,
    )
    conditioner = CategoricalConditioner(
        cfg.categorical.n_categoricals, cfg.categorical.parse_classes()
    )
    model = build_model(cfg)
    loss_fn = UnsupervisedDriftingLoss(
        conditioner=conditioner,
        drift_cfg=cfg.drift,
        cohesion_cfg=cfg.cohesion,
    )

    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        data_sampler=data_sampler,
        conditioner=conditioner,
        device=device,
    )

    trainer.train()


if __name__ == "__main__":
    main()
