# Drifting Auto-Encoder

Unsupervised categorical representation learning using Drifting Models ([arxiv:2602.04770](https://arxiv.org/abs/2602.04770)).

Generator `f: noise + optional category code → data`. Single-step inference (1-NFE). Categories emerge unsupervised via WTA or cohesion drift.

## Usage

```bash
# Train
uv run python -m dae.train --config configs/<name>.yaml [section.field=value ...]

# Submit cluster job
sbatch experiments/<NNN_name>.sh

# Sample grid (inspect diversity)
uv run python scripts/sample_grid.py --checkpoint outputs/<exp>/checkpoint_050000.pt \
  --config outputs/<exp>/config.yaml --n_per_class 32 --out outputs/<exp>/grid.png
```

Outputs + SLURM logs land in `outputs/<NNN_name>/`.

## Package structure

```
dae/
  train.py            — entrypoint (python -m dae.train)
  config.py           — nested dataclasses, CLI dot-notation, YAML I/O
  conditioning.py     — CategoricalConditioner: sample one-hot codes
  data/               — toy 2D samplers + MNIST/CIFAR DataLoaders
  models/             — mlp, conv, dit decoders
  drift/
    core.py           — compute_V, compute_drift_wta, compute_drift_conditional
    loss.py           — UnsupervisedDriftingLoss
  training/           — trainer, EMA, LR scheduler
configs/              — YAML configs for each architecture/dataset combo
experiments/          — SLURM job scripts (NNN_name.sh)
outputs/              — checkpoints, vizs, SLURM logs (gitignored)
scripts/              — offline analysis tools (sample_grid.py, ...)
```

---

## Experiment log

### 001 · toy_uncond

**H:** Base drifting (mode=base, T=0.1, raw 2D features) covers all modes of standard 2D toy distributions unconditionally.

**Outcome:** ✅ two_moons, checkerboard, eight_gaussians, two_spirals. ⚠️ four_circles: radial blur (T >> ring width ~0.03). ❌ pinwheel: arm gap ~1.9 >> T=0.1, kernels dead.

**Decision:** Base mode works for blob/curve datasets. Pinwheel needs larger T or is fine to skip.

---

### 002 · toy_cond

**H:** WTA (hard Voronoi, k-means style) and cohesion (same-label particle attraction) both discover natural modes unsupervised with K = number of modes.

**Outcome:**

| dataset | WTA | cohesion |
|---|---|---|
| two_moons K=2 | ✅ | ✅ sharper |
| checkerboard K=4 | ✅ | ✅ blurrier |
| four_circles K=4 | ⚠️ pie-slice | ✅ ring partition |
| eight_gaussians K=8 | ✅ | ❌ collapse |
| pinwheel K=5 | ✅ | ✅ |

WTA better for blobs, cohesion better for manifold geometry. Note: WTA required separating V+ (per-class row-softmax) and V− (global K_B) — joint K_B with N_neg >> N_pos pushes gen outside data support.

**Decision:** WTA is the safer default. Cohesion useful when modes have non-trivial geometry.

---

### 003 · mnist_uncond_conv

**H:** Base drifting with a small conv decoder (~800k params) generates diverse MNIST digits.

**Outcome:** ✅ Diverse digits, noise dim used. ⚠️ Quality mediocre — blurry. Conv arch too weak.

**Decision:** Unconditional drifting on MNIST confirmed. Need better architecture for quality.

---

### 004 · mnist_cond_conv

**H:** WTA and cohesion K=10 discover 10 digit classes unsupervised on MNIST.

**Outcome:** ✅ Both find 10 classes. ❌ Within-class collapse: all samples per class identical, noise dim ignored. Root cause: once all gen_c cluster at one L2 point, K_B V− has zero gradient. Loss: WTA ~2.9e-6, cohesion ~1.75e-6.

**Decision:** Fix needed — explicit within-class K_B self-repulsion to keep noise dim active.

---

### 005 · mnist_uncond_dit

**H:** DIT-Tiny (~26M params) produces sharper MNIST digits than the small conv decoder.

**Outcome:** ✅ Clearly sharper, diverse digits (all 10 classes across 64 samples). Loss ~4.1.

**Decision:** Use DIT as the decoder going forward. Next: DIT + WTA K=10 with within-class repulsion fix.

---

### 006 · wta_diversity

**H:** Adding a spread-matching diversity loss `L_div = (1/K) Σ_c (mean_pairwise_dist(gen_c) − mean_pairwise_dist(data_c))²` with `diversity_strength=0.1` prevents within-class collapse (all gen_c identical) observed in 004. On toy checkerboard K=4, gen should spread within each Voronoi cell. On MNIST conv K=10, loss should stay above ~1e-2 (not collapse to ~1e-6) and samples per class should show visible diversity.

---

### 007 · wta_collapse

**H:** Three alternative approaches to fix within-class collapse (004) in WTA K>1, tested on 5 toy datasets:
- **H1 `wta_repel`**: Add intra-class K_B repulsion (`V = V+ - V- - α·V_intra`, α=0.5). Same-class generators repel each other, preventing collapse to a single point.
- **H2 `wta_soft`**: Soft Voronoi assignment (`softmax(-dist/τ_assign)` instead of hard argmin). Smoother gradients at category boundaries should stabilize training.
- **H3 `wta_local`**: Two-level Voronoi — within each category, each generator pulls only its locally-assigned data subset. Forces generators to specialize on different data subregions.

Compare on `separation_score` (category quality), `intra_l2_mean` (collapse detector), `chamfer` (generation quality).
