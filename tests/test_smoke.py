"""Smoke test: 50-step toy training should run without error."""

import torch

from dae.conditioning import CategoricalConditioner
from dae.config import ExperimentConfig
from dae.data import build_data_sampler
from dae.drift.loss import UnsupervisedDriftingLoss
from dae.models import build_model
from dae.utils import get_device


def test_smoke_toy_training():
    """Run 50 steps of checkerboard training — should not error."""
    device = get_device()

    cfg = ExperimentConfig()
    cfg.data.dataset = "checkerboard"
    cfg.data.batch_size = 128
    cfg.model.arch = "mlp"
    cfg.model.noise_dim = 16
    cfg.model.hidden_dim = 64
    cfg.model.out_dim = 2
    cfg.categorical.n_categoricals = 1
    cfg.categorical.n_classes = 2
    cfg.drift.temperatures = [0.05]
    cfg.cohesion.cohesion_strength = 0.1
    cfg.cohesion.separation_strength = 0.0
    cfg.training.steps = 50
    cfg.training.gen_batch_size = 128
    cfg.training.lr = 1e-3

    data_sampler = build_data_sampler(cfg.data.dataset, device=device)
    conditioner = CategoricalConditioner(
        cfg.categorical.n_categoricals, cfg.categorical.parse_classes()
    )
    model = build_model(cfg).to(device)
    loss_fn = UnsupervisedDriftingLoss(
        conditioner=conditioner,
        drift_cfg=cfg.drift,
        cohesion_cfg=cfg.cohesion,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)

    for step in range(cfg.training.steps):
        model.train()
        x_data = data_sampler.sample(cfg.data.batch_size)
        z_cond = conditioner.sample(cfg.training.gen_batch_size, device)
        z_noise = torch.randn(
            cfg.training.gen_batch_size, cfg.model.noise_dim, device=device
        )
        x_gen = model(z_noise, z_cond)

        loss, info = loss_fn(x_gen, x_data, z_cond)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() > 0, "Loss should be positive"
    assert loss.item() < 100, "Loss should not explode"
    print(f"Smoke test passed. Final loss: {loss.item():.4e}")


def test_multi_categorical():
    """Test 2-categorical conditioning works."""
    device = get_device()

    conditioner = CategoricalConditioner(n_categoricals=2, classes_per_factor=[3, 3])
    z = conditioner.sample(32, device)
    assert z.shape == (32, 6), f"Expected (32, 6), got {z.shape}"

    labels = conditioner.get_labels(z)
    assert labels.shape == (32, 2), f"Expected (32, 2), got {labels.shape}"

    mask0 = conditioner.same_mask(z, 0)
    assert mask0.shape == (32, 32)

    print("Multi-categorical test passed.")


def test_config_cli():
    """Test CLI config parsing."""
    from dae.config import parse_args

    cfg = parse_args(
        [
            "--data.dataset=swiss_roll",
            "--training.steps=100",
            "--categorical.n_classes=4",
        ]
    )
    assert cfg.data.dataset == "swiss_roll"
    assert cfg.training.steps == 100
    assert cfg.categorical.n_classes == "4"
    assert cfg.categorical.parse_classes() == [4]
    print("Config CLI test passed.")


if __name__ == "__main__":
    test_config_cli()
    test_multi_categorical()
    test_smoke_toy_training()
    print("\nAll smoke tests passed!")
