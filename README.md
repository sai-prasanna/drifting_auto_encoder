# Drifting Auto-Encoder

Unsupervised disentangled representation learning via **Drifting Models** ([arxiv:2602.04770](https://arxiv.org/abs/2602.04770)).

## Core Idea

Standard drifting trains a generator `f: R^C → R^D` by minimising a drift field loss:

```
L = E[||V(f(ε))||²]    (stop-gradient target: f(ε) + V)
```

where `V = V+ - V-` is an anti-symmetric field that attracts generated samples toward real data and repels them from each other. The key property: **C ≠ D is allowed** — the input/output dimensions are decoupled, unlike flow matching or diffusion.

### Our Extension: Unsupervised Categorical Conditioning

We condition the generator on **learnable categorical codes** (one-hot vectors sampled uniformly) instead of class labels. A **cohesion loss** then attracts generated samples with the same code toward each other's kernel-weighted centroid:

```
V_total = V+ - V-                          (base drift)
        + cohesion_strength * V_same        (same-code particles cluster together)
        - separation_strength * V_diff      (optional: push different codes apart)
```

This forces the model to **self-organise**: each categorical value spontaneously learns to generate one mode of the data distribution. No labels required.

## Goals

- **Phase 1 (done):** Replicate the conditional drifting experiments from the notebook on toy 2D datasets. Verify that each categorical code maps to a distinct spatial mode.
- **Phase 2 (todo):** Scale to images (MNIST, CIFAR-10). Use multi-scale feature spaces and pretrained encoders as in the official repo.
- **Phase 3 (open question):** Multi-categorical disentanglement — can we learn `K` independent categorical codes where each captures a different factor of variation? Currently undefined; the interaction between multiple cohesion terms is unexplored.

## Results on Toy Datasets

All experiments use `n_categoricals=1`, matching notebook params exactly.

### Four Circles — Exact Replication Config

The four concentric rings experiment requires careful parameter matching to avoid degenerate solutions (two codes collapsing to the innermost ring). The following config replicates the notebook result cleanly:

```bash
uv run python -m dae \
  --data.dataset=four_circles \
  --categorical.n_classes=4 \
  --training.steps=20000 \
  --training.lr=0.001 \
  --training.seed=42 \
  --drift.temperatures=0.1 \
  --cohesion.cohesion_strength=0.1 \
  --cohesion.separation_strength=0.0 \
  --cohesion.attract_data=1.0 \
  --cohesion.repel_gen=1.0 \
  --logging.output_dir=outputs/four_circles_dae
```

Key details:
- **Kernel**: raw-exp normalization (`_compute_drift_notebook` in `drift/core.py`), not softmax — the softmax variant boosts far-away particle weights artificially, which hurts concentric ring separation.
- **Seed timing**: seed must be set before model init (done in `train.py`) so weight initialization matches.
- **Cond sampling**: one-hot codes generated on CPU then moved to device, matching the notebook's RNG stream.
- **temp=0.1**: low enough that the kernel is effectively local (cross-ring weight ≈ `exp(-1.5/0.1) ≈ 3e-7 ≈ 0`). Initialization matters — with a bad seed the inner ring can trap two codes.

| Dataset | n_classes | Steps | Temp | Status |
|---------|-----------|-------|------|--------|
| Checkerboard | 8 | 5000 | 0.05 | ✓ clean 1:1 |
| Two Moons | 2 | 5000 | 0.05 | ✓ clean 1:1 |
| Bars (2 bars) | 2 | 10000 | 0.5 | ✓ clean 1:1 |
| Spirals | 2 | 5000 | 0.1 | ✓ clean 1:1 |
| Eight Gaussians | 8 | 5000 | 0.1 | ✓ mostly 1:1 |
| Four Circles | 4 | 20000 | 0.1 | ✓ clean 1:1 (see note below) |

## Package Structure

```
dae/
  config.py           — Nested dataclasses, CLI dot-notation, YAML I/O
  conditioning.py     — CategoricalConditioner: sample one-hot codes
  train.py            — Entrypoint (python -m dae)
  data/
    toy.py            — 9 toy 2D samplers
    images.py         — MNIST / CIFAR-10 infinite DataLoader
  models/
    mlp.py            — CondMLP for toy experiments
    conv.py           — ConvDecoder for MNIST
    dit.py            — DriftDiT (full DiT with categorical conditioning)
  drift/
    core.py           — compute_drift, compute_drift_conditional
    loss.py           — UnsupervisedDriftingLoss
    normalization.py  — normalize_features, normalize_drift (for image experiments)
  training/
    trainer.py        — Step-based training loop with EMA, viz, checkpointing
    ema.py            — EMA shadow model
    scheduler.py      — Linear warmup LR scheduler
  evaluation/
    metrics.py        — categorical_usage_entropy, code_conditioned_variance_ratio
    visualization.py  — Toy scatter plots, image grids
  configs/
    toy_checkerboard.yaml
    toy_swiss_roll.yaml
    mnist.yaml
```

## Usage

```bash
# Install
uv pip install -e ".[dev]"

# Run a toy experiment
uv run python -m dae --config dae/configs/toy_checkerboard.yaml

# Override params from CLI
uv run python -m dae \
  --data.dataset=two_moons \
  --categorical.n_classes=2 \
  --training.steps=5000 \
  --drift.temperatures=0.05 \
  --cohesion.cohesion_strength=0.1 \
  --logging.output_dir=outputs/two_moons

# Run tests
uv run pytest tests/
```

## Drift Kernel

We use **bidirectional softmax normalization** (Algorithm 2 from the paper): the kernel matrix is the geometric mean of row-softmax and column-softmax over the concatenated `[gen, data]` targets. This ensures generated samples neither collapse nor explode.

## Key Design Choices

- **Step-based training** (not epoch-based) for uniform interface across toy and image.
- **No drift normalization** for toy experiments — not needed in 2D. For images, `normalize_each_V` and `normalize_features` (in `drift/normalization.py`) should be enabled.
- **EMA** on model weights for visualization and evaluation.
- **cohesion_strength** is the only knob that matters for toy disentanglement. `separation_strength` is available but was always 0 in notebook experiments.

## References

- [Drifting Models (arxiv:2602.04770)](https://arxiv.org/abs/2602.04770)
- [Unofficial PyTorch implementation](https://github.com/drifting-paper/drifting-model) (used as reference for architecture)
