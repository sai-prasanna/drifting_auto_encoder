# Drifting Auto-Encoder

Unsupervised categorical representation learning using Drifting Models ([arxiv:2602.04770](https://arxiv.org/abs/2602.04770)).

Generator `f: noise + optional category code → data`. Single-step inference (1-NFE). Categories emerge unsupervised via WTA or cohesion drift.

## Setup

```bash
uv sync          # install dependencies into .venv
```

## Training

```bash
# Basic: load a YAML config
uv run python -m dae.train --config configs/toy_base.yaml

# Override any field with dot notation
uv run python -m dae.train --config configs/toy_base.yaml \
    data.dataset=eight_gaussians \
    drift.temperatures=[0.05,0.1,0.2] \
    training.steps=20000 \
    logging.output_dir=outputs/my_run
```

Any `section.field=value` after the config overrides that field. Lists use bracket or comma syntax: `drift.temperatures=[0.05,0.1]` or `drift.temperatures=0.05,0.1`.

### Available configs

| Config | Dataset | Arch | Mode | Notes |
|--------|---------|------|------|-------|
| `toy_base.yaml` | 2D toy | mlp | base | Unconditional, T=0.1 |
| `toy_wta_singletemp.yaml` | 2D toy | mlp | wta | K-means style, T=0.1 |
| `toy_wta_multitemp.yaml` | 2D toy | mlp | wta | Multi-temp [0.02, 0.05, 0.2] |
| `mnist_wta_conv.yaml` | MNIST 32×32 | conv | wta | K=10, T=0.2, L2 features |
| `mnist_cohesion_conv.yaml` | MNIST 32×32 | conv | cohesion | K=10, T=0.2, L2 features |
| `mnist_uncond_conv.yaml` | MNIST 32×32 | conv | base | K=1 unconditional |
| `mnist_uncond_dit.yaml` | MNIST 32×32 | dit-tiny | base | DiT architecture |
| `dsprites_latent5d.yaml` | dSprites 64×64 | conv-deep | base | 5D latent, sigmoid output |

### Key config fields

| Section | Field | Default | Description |
|---------|-------|---------|-------------|
| `data` | `dataset` | `checkerboard` | `two_moons`, `eight_gaussians`, `checkerboard`, `two_spirals`, `four_circles`, `pinwheel`, `mnist`, `dsprites` |
| `model` | `arch` | `mlp` | `mlp` (toy 2D), `conv` / `conv-deep` (images), `dit-tiny` |
| `model` | `noise_dim` | `32` | Latent noise dimension |
| `model` | `noise_dist` | `normal` | `normal` or `uniform` |
| `model` | `noise_scale` | `[]` | Per-dim scale, e.g. `[5,2,0.5]` (empty = all 1.0) |
| `model` | `final_activation` | `tanh` | `tanh` for [-1,1] data, `sigmoid` for [0,1] (dSprites) |
| `categorical` | `n_categoricals` | `1` | Number of independent categorical factors (L) |
| `categorical` | `n_classes` | `2` | Classes per factor (K); total cells = K^L |
| `drift` | `mode` | `wta` | `base`, `wta`, `wta_soft`, `wta_factorial`, `wta_factorial_soft`, `cohesion`, `cohesion_factorial` |
| `drift` | `temperatures` | `[0.2]` | Kernel temps; multiple = sum drift fields |
| `drift` | `feature_space` | `l2` | `l2` (L2-normalise; required for images) or `raw` (toy 2D) |
| `training` | `steps` | `5000` | Total training steps |
| `training` | `lr` | `1e-3` | Learning rate |
| `training` | `seed` | `42` | Random seed |
| `logging` | `output_dir` | `outputs` | Checkpoints, vizs, and config saved here |
| `metrics` | `fid_interval` | `0` | 0=disabled, -1=end-only, N=every N steps |

### Training recipes

**Toy 2D — unconditional** (covers all modes of a distribution):

```bash
uv run python -m dae.train --config configs/toy_base.yaml \
    data.dataset=eight_gaussians \
    training.steps=10000
```

**Toy 2D — cohesion** (soft attraction within same-label particles + K_B base drift):

```bash
uv run python -m dae.train --config configs/toy_base.yaml \
    data.dataset=two_moons \
    drift.mode=cohesion \
    categorical.n_classes=4 \
    cohesion.cohesion_strength=0.1 \
    training.steps=10000
```

**Toy 2D — factorial cohesion** (L independent factors with per-factor marginal cohesion):

```bash
uv run python -m dae.train --config configs/toy_base.yaml \
    data.dataset=checkerboard \
    drift.mode=cohesion_factorial \
    categorical.n_categoricals=2 \
    categorical.n_classes=2 \
    cohesion.cohesion_strength=0.1 \
    drift.feature_space=raw \
    training.steps=30000
```

**Toy 2D — variance-scaled latent** (per-dim noise scale creates coarse-to-fine hierarchy):

```bash
# 10:1 ratio → z₀ captures blob index, z₁ captures within-blob jitter
uv run python -m dae.train --config configs/toy_latent_varscale.yaml \
    data.dataset=eight_gaussians \
    model.noise_dim=2 \
    model.noise_dist=uniform \
    model.noise_scale=[1,0.1] \
    training.steps=10000
```

**MNIST — unconditional** (single category, conv decoder):

```bash
uv run python -m dae.train --config configs/mnist_uncond_conv.yaml \
    training.steps=50000
```

**MNIST — cohesion K=10** (unsupervised digit clustering via cohesion):

```bash
uv run python -m dae.train --config configs/mnist_cohesion_conv.yaml \
    categorical.n_classes=10 \
    cohesion.cohesion_strength=0.1 \
    training.steps=30000
```

**MNIST — multi-temperature** (sum drift fields at multiple kernel widths):

```bash
uv run python -m dae.train --config configs/mnist_cohesion_conv.yaml \
    drift.temperatures=[0.05,0.1,0.2] \
    drift.normalize_each_V=true \
    training.steps=30000
```

**MNIST — low-dim latent with variance scaling** (2D latent atlas):

```bash
uv run python -m dae.train --config configs/mnist_latent_2d.yaml \
    model.noise_dim=2 \
    model.noise_dist=uniform \
    model.noise_scale=[3,0.3] \
    training.steps=50000
```

**dSprites — conv-deep** (binary [0,1] images, sigmoid output):

```bash
uv run python -m dae.train --config configs/dsprites_latent5d.yaml \
    model.final_activation=sigmoid \
    drift.temperatures=0.5 \
    training.steps=100000
```

**dSprites — variance-scaled 5D** (per-dim scale for disentanglement):

```bash
uv run python -m dae.train --config configs/dsprites_latent5d.yaml \
    model.noise_scale=[10,5,2,1,0.5] \
    model.final_activation=sigmoid \
    drift.temperatures=0.5 \
    training.steps=100000
```

#### Tips

- **Temperature**: T ≈ (mean inter-mode distance) / 10. Toy std-normalised: T=0.1. MNIST L2-normalised: T=0.2. Too low → dead kernels (exp underflow); too high → blurry averaging.
- **Feature space**: Always use `feature_space=l2` for images (background pixels have near-zero std → dead kernels without L2-norm). Use `raw` for toy 2D.
- **Multi-temp**: Combine coarse (large T) + fine (small T) drift fields. Use `normalize_each_V=true` to prevent the largest-T field from dominating.
- **Noise scale**: Per-dim scale `[σ₁, σ₂, ...]` creates a variance hierarchy — high-σ dims vary coarse features (digit identity), low-σ dims vary fine features (style). Useful for disentanglement.
- **Seed sweep**: Override `training.seed=0`, `training.seed=1`, etc. to assess stability across runs.

### SLURM cluster jobs

```bash
# Submit an experiment
sbatch experiments/018_factorial_wta_toy.sh

# Check status
squeue -u $USER
```

Experiment scripts live in `experiments/NNN_name.sh`. Each sets `--output` and `logging.output_dir` to `outputs/NNN_name/`. SLURM logs go to `outputs/NNN_name/slurm_<jobid>.out`.

Partitions: `2080-galvani` for toy + conv experiments, `a100-galvani` for DiT.

### Sampling from a checkpoint

```bash
uv run python scripts/sample_grid.py \
    --checkpoint outputs/<exp>/checkpoint_050000.pt \
    --config outputs/<exp>/config.yaml \
    --n_per_class 32 \
    --out outputs/<exp>/grid.png
```

## Package structure

```
dae/
  train.py            — entrypoint (python -m dae.train)
  config.py           — nested dataclasses, CLI dot-notation, YAML I/O
  conditioning.py     — CategoricalConditioner: sample one-hot codes
  data/               — toy 2D samplers + MNIST/dSprites DataLoaders
  models/             — mlp, conv, conv-deep, dit decoders
  drift/
    core.py           — compute_V (K_B drift), WTA, cohesion, factorial variants
    loss.py           — UnsupervisedDriftingLoss (wraps all drift modes)
  evaluation/         — FID, separation score, latent traversal viz
  training/           — trainer, EMA, LR scheduler
configs/              — YAML configs for each architecture/dataset combo
experiments/          — SLURM job scripts (NNN_name.sh)
outputs/              — checkpoints, vizs, SLURM logs (gitignored)
scripts/              — offline analysis tools (sample_grid.py)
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

**Outcome:** ❌ Does not fix collapse. Diversity loss alone is too weak — gen spread matches data spread early (L_div drops 0.76→0.01) but within-class collapse still occurs. MNIST variant was killed by SLURM timeout before running.

**Decision:** Abandoned. Superseded by cohesion mode (013).

---

### 007 · wta_collapse

**H:** Three alternative approaches to fix within-class collapse (004) in WTA K>1, tested on 5 toy datasets:
- **H1 `wta_repel`**: Add intra-class K_B repulsion (`V = V+ - V- - α·V_intra`, α=0.5). Same-class generators repel each other, preventing collapse to a single point.
- **H2 `wta_soft`**: Soft Voronoi assignment (`softmax(-dist/τ_assign)` instead of hard argmin). Smoother gradients at category boundaries should stabilize training.
- **H3 `wta_local`**: Two-level Voronoi — within each category, each generator pulls only its locally-assigned data subset. Forces generators to specialize on different data subregions.

Compare on `separation_score` (category quality), `intra_l2_mean` (collapse detector), `chamfer` (generation quality).

**Outcome:** ❌ None of the three approaches solve within-class collapse. All three variants still collapse gen_c to a single point per category on toy datasets. The fundamental issue is that once generators cluster, V⁻ gradient vanishes — additive fixes (intra-repulsion, soft assignment, local Voronoi) don't overcome this attractor.

**Decision:** Abandoned WTA-based collapse fixes. The problem requires a fundamentally different approach → led to continuous latent partitioning (008) and cohesion mode (013).

---

### 008 · latent_partition

**H:** Replace categorical codes with a low-dim continuous Gaussian latent (noise_dim ∈ {1,2,3,4}, no categories). A smooth MLP f: R^d → R² **must** partition latent space into contiguous regions mapping to distinct modes, because it cannot jump between separated clusters without crossing the gap (where V⁻ repulsion penalizes). This gives disentanglement as a topological consequence of smoothness, not as an explicit objective. Test on 6 toy distributions × 4 latent dims, mode=base, T=0.1, 30k steps.

**Outcome:** ✅ Works brilliantly for 1D and 2D on all toy datasets.

- **1D**: R partitions into contiguous intervals per mode. two_moons: clean binary split (z<0 → moon 1, z>0 → moon 2). eight_gaussians: 8 ordered intervals threaded through all blobs. two_spirals: ordered by angle along each arm. Traversal curves show smooth, continuous mappings.
- **2D**: z₀ and z₁ pick up different factors of variation without any disentanglement objective. eight_gaussians: z₀ ≈ x-position, z₁ ≈ y-position (near-identity map). four_circles: one dim encodes radius, other encodes angle. checkerboard: z₀/z₁ align with the grid axes.
- **3D/4D**: Extra dims are redundant for 2D data — traversals show the network learns to mostly ignore them or use them for minor adjustments.

**Decision:** Low-dim continuous latent + smoothness gives disentanglement for free. This is more fundamental than WTA/categories — it's pure geometry. The latent topology mirrors the data topology because the network is forced to be a (locally) smooth map.

Also launched **008b**: 2D Gaussian latent → MNIST via conv decoder (job 2390531). Should produce a "digit atlas" — a 2D map where each region decodes to a different digit class.

**Ideas for future experiments:**

*Continuous → discrete:*
1. **Annealing continuous → discrete**: Start with a soft K-simplex (Gumbel-Softmax, τ=1) and anneal τ→0 over training. Early on, smooth gradients everywhere; as τ drops, assignments crystallize into hard categories. The drifting loss pushes soft clusters apart, annealing sharpens them.
2. **Temperature schedule on V+ kernel**: Anneal drift temperature from large (coarse attraction) to small (fine-grained). Simulated annealing on the assignment problem — no new components, just a schedule.
3. **VQ on top of continuous latent**: Start with 2D Gaussian (which works), then add a VQ layer that snaps 2D points to K learned codebook vectors, with commitment loss annealed 0→1.

These come from the observation that the continuous latent naturally discovers the right partition — the question is how to discretize it. The smooth → sharp transition avoids the chicken-and-egg problem of categorical assignment (no gradient signal at init).

*Coarse-to-fine latent structure:*
4. **Hierarchical noise injection**: Inject different 1D Gaussian latents at different decoder layers. Early layers get a "coarse" latent (e.g., z₀ controlling class/mode), later layers get "fine" latents (e.g., z₁, z₂ controlling style/detail). The network depth naturally separates coarse structure from fine detail.
5. **Variance-scaled latents**: Give each latent dimension a different prior variance — e.g., z₀ ~ N(0, σ²_large), z₁ ~ N(0, σ²_small). Large-variance dims dominate early and capture coarse factors; small-variance dims capture fine variation. This is like a soft version of PCA ordering, but learned end-to-end through the drifting loss. The drifting field strength scales with the variance, so high-variance dims get assigned to high-variance data factors.

*Disentanglement benchmarks:*
6. **dSprites / Shapes3D**: Test on standard disentanglement datasets (shape, scale, rotation, position, color). These have known ground-truth factors — can directly measure whether each latent dim captures a single factor. The smoothness argument predicts that a d-dim latent (d = number of factors) should discover an axis-aligned partition, since these factors are roughly independent. This would give quantitative DCI / MIG scores, not just visual inspection.

**H (008b, MNIST decoder scaling):** A 2D Gaussian latent into MNIST is fundamentally limited by the 2D bottleneck (~10-20D intrinsic manifold squeezed to 2D), not by decoder capacity. Bigger decoders (deeper conv, DIT) will make individual digits sharper but won't fix coverage — the atlas will have gaps and mode blending at boundaries regardless. Testing: conv (3 deconv, ~800k), deeper conv (4 stages + res blocks, ~9M), DIT-Tiny (~9M).

---

### 009 · variance_scaling

**H:** Per-dim prior variance (z_i ~ N(0, σ_i²)) induces coarse-to-fine ordering without any explicit objective. High-σ dims dominate the drifting field and capture coarse factors; low-σ dims capture fine variation. This is a soft PCA ordering learned end-to-end.

Test on 2D latent × 3 toy datasets × 3 scale ratios (σ₀:σ₁ = 1:1, 10:1, 100:1).

**Outcome:** ✅ Variance scaling induces coarse-to-fine ordering on all three datasets. High-σ dim captures coarse structure (which cluster/square), low-σ dim captures fine within-cluster variation.

- **eight_gaussians**: 1:1 — both dims mix coarse and fine. **10:1** — z₀ (σ=3) achieves Spearman correlation 0.991 with blob index (near-perfect coarse angular ordering), z₁ (σ=0.3) has Spearman 0.019 (pure within-blob jitter). 100:1 — too extreme, σ₁=0.1 so small the network can barely use z₁.
- **checkerboard**: 1:1 — z₀ ≈ x-axis, z₁ ≈ y-axis. **10:1** — z₀ selects which of the 4 checker squares (coarse, discrete), z₁ controls position within the square (fine, continuous). The natural coarse/fine decomposition is "which square" vs "where in square", not x vs y — both have different effective scales.
- **four_circles**: Partial success — z₀ threads through rings but in a spiral pattern rather than cleanly separating radius from angle. The concentric ring geometry is harder to factorize with a smooth 1D mapping.

| | 1:1 baseline | 10:1 (σ₀=3, σ₁=0.3) |
|---|---|---|
| eight_gaussians | ![](results/009_variance_scaling/eight_gaussians_1to1.png) | ![](results/009_variance_scaling/eight_gaussians_10to1.png) |
| checkerboard | | ![](results/009_variance_scaling/checkerboard_10to1.png) |
| four_circles | | ![](results/009_variance_scaling/four_circles_10to1.png) |

**Decision:** Variance scaling is a simple, effective knob for coarse-to-fine hierarchy. The 10:1 ratio is the sweet spot — 100:1 overshoots by starving the fine dim. Works best when data has a natural discrete coarse factor (blobs, squares). Next: test on dSprites/Shapes3D with known ground-truth factors at different cardinalities.

---

### 010 · dsprites_disentangle

**H:** Systematic study of latent disentanglement on dSprites and MNIST. Key questions:

1. **Does dSprites generation work?** Unconditional 32D baseline — can the model produce all 3 shapes at various positions/scales?
2. **Does 2D latent naturally factorize dSprites?** In 008, 2D latent on toy datasets showed clean factorization (x/y position, radius/angle). Does this extend to dSprites (5 factors squeezed into 2D)?
3. **Gaussian vs uniform noise**: Does the noise distribution affect factorization? Uniform gives equal density everywhere (every z equally likely), Gaussian concentrates near origin (smooth atlas center, degraded corners).
4. **Does variance scaling help?** 5D with σ=[10,5,2,1,0.5] at T=0.1 and T=0.2 — does asymmetric prior improve axis-alignment?

| Task | Dataset | Latent | Noise dist | Variance | Steps |
|------|---------|--------|------------|----------|-------|
| 0 | MNIST 32×32 | 2D | uniform | σ=[1,1] | 30k |
| 1 | dSprites 64×64 | 2D | normal | σ=[1,1] | 50k |
| 2 | dSprites 64×64 | 2D | uniform | σ=[1,1] | 50k |
| 3 | dSprites 64×64 | 32D | normal | none | 50k |
| 4 | dSprites 64×64 | 5D | normal | σ=[10,5,2,1,0.5] | 50k |
| 5 | dSprites 64×64 | 5D | normal | σ=[10,5,2,1,0.5] | 50k |

Tasks 4/5 differ only in temperature (T=0.1 vs T=0.2).

**Ideas:**
- **Learned per-dim variance**: Instead of fixed σ, learn μ_i and σ_i per latent dim via reparameterization. Regularize with KL(N(μ_i, σ_i²) || N(0,1)) weighted by λ. Like a VAE prior without an encoder — the "reconstruction" signal comes from the drifting field (particle attract/repel) rather than encoder likelihood. The information bottleneck is purely geometric (generator smoothness forces factorization) rather than rate-distortion. The model discovers its own variance hierarchy.

**Outcome:** ❌ dSprites generation does not work via vanilla drifting. Drift goes to ~0, loss ~2-3e-8, but generated shapes are not valid (blurry blobs, no recognizable shapes/positions/scales). MNIST task 0 works (2D atlas with diverse digits). Variance scaling on dSprites creates some hierarchy (high-σ dims vary more) but doesn't cleanly factorize.

| dSprites 32D unconditional | dSprites 2D normal |
|---|---|
| ![](results/010_dsprites/dsprites_uncond_32d.png) | ![](results/010_dsprites/dsprites_2d_normal.png) |

**Decision:** dSprites requires a different approach — the pixel-space drifting field cannot learn the discrete shape factor. Focus MNIST experiments on continuous latent + cohesion instead.

---

### 011 · simple_decoder

**H:** The DeepConvDecoder (9.3M params, ResBlocks, GroupNorm) is overparameterized for dSprites — it can produce plausible ellipses without using all latent dimensions, leading to shape mode collapse. The standard beta-TCVAE decoder (0.66M, no FC, all-conv from 1×1, BatchNorm+ReLU) forces all spatial structure through conv layers, making the latent more informative. Controlled comparison: conv-simple vs conv-deep at 32D and 2D.

| Task | Arch | Latent | Params | Notes |
|------|------|--------|--------|-------|
| 0 | conv-simple | 32D | 0.66M | main test |
| 1 | conv-simple | 2D | 0.66M | factorization test |
| 2 | conv-deep | 32D | 9.3M | baseline (≈ 010 task 3) |
| 3 | conv-deep | 2D | 9.3M | baseline (≈ 010 task 1) |

**Outcome (dSprites):** Generation quality is poor across all variants. Checkerboard artifacts appear from step 5000 (especially in fine-scale dims z4). By 50k steps `drift→0` — the generators converge in L2-normed pixel space but the decoder never produces clean images. The drift dying before the decoder converges is the core failure mode. See 013 for root-cause investigation.

---

### 012 · toy_hierarchy

**H:** Variance scaling forces coarse-to-fine factorization in latent dims. Tested across four toy datasets with increasing structural complexity. Equal-variance baselines should show entangled latents; uniform noise should give cleaner factorization than gaussian.

**Datasets:**
- `eight_gaussians`: 8 blobs on a ring. 2D latent — angular (coarse) vs intra-blob (fine).
- `hierarchical_blobs`: 3 macro-clusters × 3 sub-clusters = 9 blobs. 3D latent — macro/meso/fine.
- `two_eight_gaussians`: 2 offset groups of 8 blobs each (same radius, centers at ±5). 3D latent — group identity / angular / fine.
- `four_eight_gaussians`: 4 corner groups of 8 blobs each (32 total). 3D latent — quadrant / angular / fine.

**Scripts:**
- [`012_toy_hierarchy.sh`](experiments/012_toy_hierarchy.sh) — 8g + hier baselines (9 tasks, 10k steps)
- [`012a_2x8g_sweep.sh`](experiments/012a_2x8g_sweep.sh) — 2x8g σ sweep (6 tasks, 20k steps)
- [`012b_2x8g_long.sh`](experiments/012b_2x8g_long.sh) — best 2x8g variants (3 tasks, 100k steps)
- [`012c_4x8g_long.sh`](experiments/012c_4x8g_long.sh) — 4x8g 3D latent (3 tasks, 100k steps)

**Key runs:**

| Dataset | Noise | Scale | Steps | Script | Key result |
|---------|-------|-------|-------|--------|------------|
| eight_gaussians | uniform | equal | 10k | 012 #0 | Entangled |
| eight_gaussians | uniform | [1, 0.1] | 10k | 012 #1 | Clean factorization |
| eight_gaussians | normal | equal | 10k | 012 #2 | Entangled |
| eight_gaussians | normal | [1, 0.1] | 10k | 012 #3 | Factorized, less clean |
| hierarchical_blobs | uniform | equal | 10k | 012 #4 | Entangled |
| hierarchical_blobs | uniform | [1, 0.3, 0.03] | 10k | 012 #5 | 3-level hierarchy |
| hierarchical_blobs | normal | [1, 0.3, 0.03] | 10k | 012 #7 | Hierarchy swapped |
| hierarchical_blobs | normal | [3, 0.3, 0.01] | 10k | 012 #8 | Hierarchy correct (extreme ratio) |
| two_eight_gaussians | uniform | [1, 0.1, 0.01] | 20k | 012a #1 | z0 clean sweep, z1 too constrained |
| two_eight_gaussians | uniform | [1, 0.3, 0.03] | 20k | 012a #2 | Balanced |
| two_eight_gaussians | uniform | [1, 0.5, 0.02] | 20k | 012a #3 | Best: z0=group, z1=within-group loops |
| two_eight_gaussians | uniform | [1, 1, 0.02] | 20k | 012a #4 | z0/z1 entangled, z2 fine |
| two_eight_gaussians | normal | [1, 0.2, 0.02] | 20k | 012a #5 | Similar to uniform |

**012b (100k steps):** Best 3 uniform on 2x8g — extreme [1,0.1,0.01], middle [1,0.3,0.03], generous [1,0.5,0.02].
**012c (100k steps):** 4x8g with 3D latent — same σ as 012b: extreme [1,0.1,0.01], middle [1,0.3,0.03], generous [1,0.5,0.02].

**Outcome — top findings:**

**1. Variance scaling reliably forces coarse-to-fine factorization.** High-σ dims capture large-scale structure, low-σ dims capture fine jitter. Equal variance = entangled every time. Consistent across all datasets. Evidence: 8g equal vs varscale, hier equal vs varscale.

| 8g: uniform equal (entangled) | 8g: uniform varscale (factorized) |
|---|---|
| ![](results/012_toy_hierarchy/8g_uniform_equal.png) | ![](results/012_toy_hierarchy/8g_uniform_varscale.png) |

| hier: uniform varscale (3-level) | hier: normal varscale (swapped) |
|---|---|
| ![](results/012_toy_hierarchy/hier_uniform_varscale.png) | ![](results/012_toy_hierarchy/hier_normal_varscale.png) |

**2. Uniform noise gives more reliable ordering than Gaussian.** Bounded support [-σ, σ] rigidly constrains each dim's reach. Gaussian tails let medium-σ dims leak into coarse territory, causing hierarchy swaps. Evidence: hier normal σ=[1,0.3,0.03] swaps hierarchy; extreme σ=[3,0.3,0.01] (300:1 ratio) needed to fix it. Uniform works at 33:1 ratio.

| Normal extreme σ=[3, 0.3, 0.01] fixes hierarchy |
|---|
| ![](results/012_toy_hierarchy/hier_normal_varscale_extreme.png) |

**3. σ ratio controls factorization quality; sweet spot is ~5-10× between adjacent dims.** On 2x8g, σ=[1,0.1,0.01] (10×) gives clean z0 but z1 too constrained. σ=[1,1,0.02] (equal top dims) entangles z0/z1. σ=[1,0.5,0.02] (2× then 25×) gives best balance: z0 captures group identity, z1 loops within groups. Evidence: 2x8g sweep across 5 σ settings, random-anchor traversals.

| 2x8g: uniform [1, 0.5, 0.02] (color map) | Random-anchor traversals |
|---|---|
| ![](results/012_toy_hierarchy/2x8g_offset_uniform_1_0.5_0.02.png) | ![](results/012_toy_hierarchy/traversal_2x8g_offset_uniform_1_0.5_0.02.png) |

| 8g: random-anchor traversals (clean coarse/fine) |
|---|
| ![](results/012_toy_hierarchy/traversal_8g_uniform_varscale.png) |

**4. 012b (100k): longer training confirms σ=[1,0.5,0.02] as best on 2x8g.** At 100k steps all three σ settings converge cleanly. Generous [1,0.5,0.02] gives the fullest traversal range: z0 = group identity (left vs right), z1 loops within a group, z2 = fine blob jitter. Extreme [1,0.1,0.01] — z0 clean but z1 traversal is very short (too compressed). Middle [1,0.3,0.03] — z1 has some cross-group leakage.

| 2x8g generous [1, 0.5, 0.02] 100k | 2x8g extreme [1, 0.1, 0.01] 100k | 2x8g middle [1, 0.3, 0.03] 100k |
|---|---|---|
| ![](results/012_toy_hierarchy/2x8g_generous_100k.png) | ![](results/012_toy_hierarchy/2x8g_extreme_100k.png) | ![](results/012_toy_hierarchy/2x8g_middle_100k.png) |

**5. 012c (4x8g): 3D continuous latent cannot encode 4-way group identity.** z0 is a scalar — it splits the 4 groups into at most 2 halves (left/right). z1 then captures within-half angular structure. The 4th-group axis is simply missing from a 3D continuous latent; encoding 4 discrete groups requires either a 2D coarse subspace or categorical latents (WTA). Generous [1,0.5,0.02] gives the most interpretable traversals of the three σ settings.

| 4x8g generous [1, 0.5, 0.02] 100k | 4x8g middle [1, 0.3, 0.03] 100k | 4x8g extreme [1, 0.1, 0.01] 100k |
|---|---|---|
| ![](results/012_toy_hierarchy/4x8g_generous_100k.png) | ![](results/012_toy_hierarchy/4x8g_middle_100k.png) | ![](results/012_toy_hierarchy/4x8g_extreme_100k.png) |

**Decision:** Uniform noise + variance scaling is the reliable recipe for continuous hierarchical factorization. Adjacent-dim σ ratio of ~2-10× gives good factorization; too extreme constrains medium dims, too mild entangles. Sweet spot: generous ratios (2-5×) between coarse dims, larger ratio (10-25×) between medium and fine. **Key limit:** a single continuous dim can only encode binary splits — 4+ discrete groups require categorical (WTA) latents or multiple coarse dimensions.

---

### 013 · simple_dec_debug

**H:** dSprites generation fails because T=0.2 is too small for 64×64 L2-normed pixel space (4096 dims, mean inter-image dist ~0.5). Kernels die early → drift→0 → generator stops learning → decoder never converges to clean binary images. MNIST (32×32, 1024 dims) should succeed with the same architecture. Temperature sweep on dSprites will reveal the live-kernel threshold.

**V+/V- norm logging** (just added) will show *when* V+≈V- (convergence) vs both dropping to zero (dead kernels).

**Runs** ([`013_simple_dec_debug.sh`](experiments/013_simple_dec_debug.sh), array 0–12, job 2397726):

| Task | Dataset | Latent | Mode | T | Steps | Goal |
|------|---------|--------|------|---|-------|------|
| 0 | MNIST 32×32 | 5D varscale [5,2,1,0.5,0.1] | base | 0.2 | 50k | Baseline |
| 1 | MNIST 32×32 | 2D uniform | base | 0.2 | 50k | 2D atlas quality |
| 2 | dSprites 64×64 | 5D varscale | base | 0.2 | 50k | Repro 011 with V-norms |
| 3 | dSprites 64×64 | 5D varscale | base | 0.5 | 50k | Warmer kernels |
| 4 | dSprites 64×64 | 5D varscale | base | 1.0 | 50k | Much warmer kernels |
| 5 | dSprites 64×64 | 5D varscale | base | 0.2 | 100k | Longer training |
| 6 | MNIST 32×32 | 1D Gaussian K=1 | base | 0.2 | 50k | 1D traversal |
| 7 | MNIST 32×32 | 1D Gaussian K=10 | base | 0.2 | 50k | Categories + 1D noise |
| 8 | MNIST 32×32 | 1D Gaussian K=10 | cohesion | 0.2 | 50k | Cohesion grouping |
| 9 | MNIST 32×32 | 1D uniform K=1 | base | 0.2 | 50k | Uniform vs Gaussian geometry |
| 10 | dSprites 64×64 | 2D uniform | base | 0.2 | 50k | Minimal dSprites latent |
| 11 | MNIST 32×32 | 4D Gaussian K=10 | cohesion | 0.2 | 50k | Richer continuous + cohesion |
| 12 | MNIST 32×32 | 16D Gaussian K=10 | cohesion | 0.2 | 50k | High-dim continuous + cohesion |

**Outcome:**
- **MNIST + cohesion, low strength (0.01):** diverse generation across digit classes (tasks 8, 11, 12). Cohesion at 0.01 is enough to group same-class samples without collapsing them — lower than the 0.05–0.1 used in earlier experiments.
- **MNIST 5D varscale [5,2,1,0.5,0.1] (task 0):** does not produce useful factorization. Variance scaling in pixel L2-space does not translate cleanly to perceptual factors; high-σ dims collapse to identity/style variation rather than a clean coarse-to-fine hierarchy.
- **dSprites 64×64:** consistently fails across all temperature and training-length variants (tasks 2–5, 10). Root cause unclear.

**Decision:** MNIST cohesion with low strength (≈0.01) is the working recipe for diverse K-class generation. Drop varscale for MNIST. dSprites remains unsolved — next attempt: T=0.1 and T=0.07.

---

### 014 · silhouette_toy

**H:** The silhouette score (newly added) should peak at the dataset's natural cluster count K and degrade for over/under-segmentation. Specifically:
- `two_moons`: best at K=2, plateau or degradation at K=3, potentially recovers at K=4 (arcs)
- `four_circles`: peaks at K=4
- `checkerboard`: peaks at K=4
- `two_spirals`: peaks at K=2
- `pinwheel`: peaks at K=6 (six arms)
- `eight_gaussians`: monotonically increasing through K=6 (natural K=8, unseen in sweep)

**Runs** ([`014_silhouette_toy.sh`](experiments/014_silhouette_toy.sh), array 0–29):
6 datasets × K∈{2,3,4,5,6} = 30 jobs. Mode=cohesion (strength=0.05–0.1), noise_dim=2, T=0.1 (raw 2D features), 30k–200k steps.

**Silhouette / Separation scores** (final checkpoint, highest-step run per cell):

| Dataset | K=2 | K=3 | K=4 | K=5 | K=6 | Notes |
|---|---|---|---|---|---|---|
| two_moons | 0.422 / 2.00 | 0.410 / 2.02 | 0.410 / 2.17 | 0.449 / 2.25 | **0.486 / 2.33** | — |
| two_spirals | 0.039 / 0.46 | 0.069 / 0.31 | 0.003 / 0.58 | 0.031 / 1.04 | 0.093 / 1.42 | all low |
| checkerboard | 0.400 / 2.49 | 0.414 / 2.50 | 0.361 / 2.45 | 0.336 / 2.58 | **0.476 / 3.01** | — |
| eight_gaussians* | 0.437 / 2.25 | 0.373 / 1.55 | 0.498 / 2.15 | 0.542 / 2.84 | **0.602 / 2.60** | low coh=0.01 |
| four_circles | **0.201 / 0.07** | 0.042 / 0.12 | 0.085 / 0.89 | 0.108 / 1.00 | 0.029 / 0.73 | 100–200k steps |
| pinwheel | 0.368 / 2.18 | 0.430 / 2.41 | 0.421 / 2.56 | **0.465 / 2.72** | 0.386 / 2.66 | — |

*eight_gaussians used cohesion=0.01 and 60k–200k steps; others used 0.05–0.1 and 30k steps.

**Outcome:**
- **noise_dim=2 (2 Gaussian dims) is necessary** for the hybrid latent to function; the continuous part covers within-category spread while categories handle discrete structure.
- **Silhouette does not peak at natural K** for most datasets. Instead it increases with K (two_moons, checkerboard, eight_gaussians) — more categories sub-divide each mode into arcs/patches, improving intra-class compactness faster than it hurts inter-class separation.
- **eight_gaussians (K<8):** low cohesion (0.01) is crucial; with it, silhouette rises monotonically through K=6 (natural K=8 not reached in sweep). With K<8 the categories map to arbitrary subsets of modes — not necessarily adjacent ones — because symmetry is broken only by noise, not spatial proximity.
- **four_circles:** topologically hard. K=2 gives the best silhouette (0.201) but still very low separation (0.07). Visually, longer training (100–200k steps) yields 2 arcs in the first two circles (categories) while remaining circles collapse onto the 2-Gaussian continuous component. Topological mismatch (rings vs blobs) limits categorical disentanglement.
- **two_spirals:** all silhouettes ≤0.093 — interleaved spiral topology is incompatible with cohesion-based cluster assignment.

| two_moons K=2 | eight_gaussians K=4 | checkerboard K=4 | two_spirals K=2 |
|---|---|---|---|
| ![](results/014_silhouette_toy/two_moons_k2.png) | ![](results/014_silhouette_toy/eight_gaussians_k4.png) | ![](results/014_silhouette_toy/checkerboard_k4.png) | ![](results/014_silhouette_toy/two_spirals_k2.png) |

**Decision:** Silhouette is a useful diagnostic (tracks separation trends) but does not recover natural K for topologically non-trivial datasets. The natural K hypothesis is only validated for eight_gaussians (monotone increase toward K=8). Key recipe: noise_dim≥2 + low cohesion strength for datasets with many Gaussian modes; higher cohesion tolerable for simpler topologies. Spiral/ring geometries require a fundamentally different approach (e.g. latent topology matching).

---

### 015 · dsprites_base

**H:** dSprites base-drift failures in 013 were caused by a data normalization bug: `imgs * 2 - 1` maps binary {0,1} pixels to {-1,+1}. With 93% background at -1, all L2-normed features collapse to a single direction (dot=0.957±0.003 with the mean), leaving essentially no discriminative signal. The generator trivially converges to "output all-black" (the data mean) within 200 steps.

**Fix:**
- `dae/data/images.py`: keep dSprites in [0,1] (background=0, sprite=1). Background pixels contribute nothing to the L2 norm; only sprite pixels matter, giving dot=0.264±0.054 (18× more variation).
- `dae/models/conv.py`: add `final_activation` param (`tanh`/`sigmoid`). Use `sigmoid` for [0,1] output.
- Temperature for [0,1] dSprites: data-data dist mean=1.20. T=0.5 → kernel≈0.11 (~9 eff. neighbours). T=0.2 → kernel≈0.01 (too sparse, control).

**Runs** ([`015_dsprites_base.sh`](experiments/015_dsprites_base.sh), array 0–5):

| Task | Latent | T | Steps | Goal |
|------|--------|---|-------|------|
| 0 | 2D uniform | 0.5 | 50k | Primary fix validation |
| 1 | 2D uniform | 1.0 | 50k | Broader kernels |
| 2 | 2D uniform | 0.2 | 50k | Control — expect failure |
| 3 | 5D varscale | 0.5 | 100k | Disentanglement |
| 4 | 5D varscale | 1.0 | 100k | Disentanglement, broad |
| 5 | 2D uniform | 0.5 | 100k | Longer training |

**Outcome:** ❌ Still fails. The [0,1] fix reduces feature collapse (dot=0.26 vs 0.96) but drift dies within 500 steps across all runs — v+=v-≈0.003 (4× lower than working MNIST: 0.013), loss floors at ~5-8e-8 and stays flat. Identical pattern across T=0.2/0.5/1.0 and 2D/5D latent dims; even 100k steps show no improvement. First submission (arrays 0-3) crashed immediately — noise_scale=[10,5,2,1,0.5] from config conflicted with noise_dim=2 (tensor shape mismatch); fixed in re-runs. See [`results/015_dsprites_base_2d_T0.5.png`](results/015_dsprites_base_2d_T0.5.png).

**Decision:** Data normalization fix necessary but not sufficient. Abandoned — no further dSprites without a different feature space.

---

### 016 · dsprites_32d

**H:** 2D noise (015) may lack capacity to represent dSprites' 5 factors of variation. 32D Gaussian noise gives the generator more freedom. Temperature sweep tests whether very cold T (≈ hard nearest-neighbour) avoids the blob-averaging problem seen at moderate T: with T=0.01 the softmax is essentially 1-NN so each gen particle moves toward its single nearest data image → sharper outputs.

**Runs** ([`016_dsprites_32d.sh`](experiments/016_dsprites_32d.sh), array 0–3, jobs 2403408–10 + pending):

| Task | Latent | T | Steps | Notes |
|------|--------|---|-------|-------|
| 0 | 32D Gaussian | 0.01 | 50k | Dead — kernel underflow (exp(-120)=0), v+=v-=0 |
| 1 | 32D Gaussian | 0.10 | 50k | Plateau loss~7e-7, drift≈0.001 |
| 2 | 32D Gaussian | 0.20 | 50k | Plateau loss~1.4e-7, drift≈0 |
| 3 | 32D Gaussian | [0.02,0.05,0.2] | 50k | Alive (drift=0.003) but plateau, v+≈v- |

**Outcome:** All single-temp runs dead or plateaued. Multi-temp alive but stagnant — v+ and v- approximately cancel everywhere. See [`results/016_dsprites_32d_mt.png`](results/016_dsprites_32d_mt.png).

**Decision:** Try conv-deep (residual + GroupNorm, no BatchNorm collapse) → 017.

---

### 017 · dsprites_deepconv

**H:** conv-simple uses BatchNorm which may collapse at init, giving the generator a flat starting landscape. conv-deep uses GroupNorm + residual blocks — more expressive and less prone to output collapse. Same 32D noise + multi-temp [0.02, 0.05, 0.2]. Also run 100k steps to allow more time.

**Runs** ([`017_dsprites_deepconv.sh`](experiments/017_dsprites_deepconv.sh), array 0–1, job 2404428):

| Task | Arch | T | Steps | Goal |
|------|------|---|-------|------|
| 0 | conv-deep, 32D | [0.02,0.05,0.2] | 50k | Can it escape plateau? |
| 1 | conv-deep, 32D | [0.02,0.05,0.2] | 100k | Longer training |

**Outcome:** ❌ No improvement. Kernels alive (v+≈v-≈0.013, same scale as working MNIST runs), but loss jumps to ~1e-5 by step 500 and is completely flat through 50k and 100k steps. No loss decrease at all — unlike MNIST where loss drops ~40× over 20k steps. conv-deep and conv-simple show identical dynamics; architecture is not the bottleneck. Initial runs on 2080 (jobs 2404428-29) failed with a config parse error (`[0.02` not parsed as list in shell array), OOM on 2080 with larger batch. See [`results/017_dsprites_deepconv_mt_100k.png`](results/017_dsprites_deepconv_mt_100k.png).

**Decision:** dSprites in L2 pixel space stagnates for an unknown reason — kernels are not dead but the decoder makes no progress. Left open for now; next approach would require understanding why MNIST escapes this plateau but dSprites does not.

---

### 018 · factorial_wta_toy

**H:** Soft data assignment (softmax over centroid distances rather than hard Voronoi) fixes WTA's dead-kernel collapse while preserving a principled V=0 equilibrium. Testing two configurations with equal total cell count (4): (A) L=1,K=4 — single categorical, comparable to cohesion K=4 from exp 014 but with category-conditional V+ instead of global V+; (B) L=2,K=2 — two independent factors, expected to exploit factorial structure (checkerboard 2×2). If cohesion's advantage is purely from softness, A should match it; if factorial structure matters, B should outperform A on checkerboard.

**Runs** ([`018_factorial_wta_toy.sh`](experiments/018_factorial_wta_toy.sh), array 0–9, job TBD):

| Tasks | Condition | Dataset | Notes |
|-------|-----------|---------|-------|
| 0–4   | L=1, K=4  | all 5   | soft conditional V+, single categorical |
| 5–9   | L=2, K=2  | all 5   | soft factorial V+, two independent factors |

Job 2404531 (2404518 cancelled — coverage failure with row-softmax V+; reimplemented with intra-group K_B drifting: compute_V(gen_c, data_c, gen_c) per category).

**Outcome:** L1K4 outperforms L2K2 on most datasets. Separation scores (L1K4 | L2K2): two_moons 2.5|0.6, checkerboard 3.9|2.0, two_spirals 3.0|2.2, pinwheel 2.8|2.1, four_circles 2.6|1.9. L2K2 consistently worse — the factorial decomposition hurts, not helps, with K_B drifting as the coverage mechanism. two_spirals L1K4 achieves sil=0.70 but chamfer=0.41 (poor spatial coverage). Qualitatively, two_spirals shows K=4 categorical blocks without smooth manifold structure — hard boundaries between categories but no smooth interpolation along the spiral arms. See [`results/018_two_spirals_L1K4.png`](results/018_two_spirals_L1K4.png) and [`results/018_two_spirals_L2K2.png`](results/018_two_spirals_L2K2.png).

**Decision:** intra-group K_B drifting partitions data into compact blobs per category but doesn't learn the topology of continuous manifolds (spirals, rings). Need per-factor cohesion to add compactness along the relevant axis → 019.

---

### 019 · cohesion_factorial_toy

**H:** Per-factor marginal cohesion (`cohesion_factorial`) gives the best of both worlds — coverage from K_B base drift + compactness from per-factor cohesion. For L=2, K=2: cohesion on factor l attracts particles sharing label c_l regardless of other factors, making each categorical identify a compact "slice" of the data manifold while preserving the factorial structure (unlike joint labels which collapse to K^L independent clusters). Compare: (A) L=1,K=4 `cohesion_factorial` should match exp-014 cohesion (sanity check); (B) L=2,K=2 `cohesion_factorial` should produce compact manifolds per factor; (C) L=2,K=2 `wta_factorial_soft` (coverage-only, from exp-018) included as reference.

**Runs** ([`019_cohesion_factorial_toy.sh`](experiments/019_cohesion_factorial_toy.sh), array 0–14, job TBD):

| Tasks | Mode | Config | Dataset | Notes |
|-------|------|--------|---------|-------|
| 0–4   | cohesion_factorial | L=1, K=4 | all 5 | sanity check vs exp-014 cohesion |
| 5–9   | cohesion_factorial | L=2, K=2 | all 5 | per-factor marginal cohesion |
| 10–14 | wta_factorial_soft | L=2, K=2 | all 5 | coverage-only reference (exp-018 reimpl) |

**Outcome:** Skipped — superseded by 021 (residual_cohesion_toy), which runs `cohesion_factorial` as a baseline alongside `cohesion_residual` on the same toys. The `wta_factorial_soft` arm (tasks 10–14) is no longer relevant since WTA approaches were abandoned (006/007).

**Decision:** No need to run. See 021 for factorial vs residual cohesion results.

---

### 020 · mnist_gn_sweep

**H:** GroupNorm (instead of BatchNorm) in conv-simple decoder enables stable training with smaller batch sizes and removes batch-size dependence. Test 4 configurations on MNIST 32×32 with GroupNorm, 50k steps, T=0.2, L2 feature space:

| Task | Latent | Mode | Variance | Notes |
|------|--------|------|----------|-------|
| 0 | 2D | base | σ=[1,1] | uniform baseline atlas |
| 1 | 2D | base | σ=[3,0.3] | varscale atlas |
| 2 | 3D | base | σ=[3,1,0.1] | 3D varscale traversals |
| 3 | 2D | cohesion K=10 | σ=[1,1] | cohesion with GroupNorm |

**Outcome:** ✅ GroupNorm works — all 4 runs converge stably (loss ~8-10e-8, v+≈v-≈0.014). Qualitatively:
- **2D uniform**: Good digit atlas with smooth transitions across the 2D grid. All 10 digit classes visible. See [`results/020_mnist_gn_sweep/mnist_2d_uniform.png`](results/020_mnist_gn_sweep/mnist_2d_uniform.png).
- **2D varscale**: Similar quality atlas, σ=[3,0.3] creates elongated latent distribution. See [`results/020_mnist_gn_sweep/mnist_2d_varscale.png`](results/020_mnist_gn_sweep/mnist_2d_varscale.png).
- **3D varscale**: Traversals show z0 (σ=3) controls digit identity, z1 (σ=1) varies style, z2 (σ=0.1) nearly constant. See [`results/020_mnist_gn_sweep/mnist_3d_varscale.png`](results/020_mnist_gn_sweep/mnist_3d_varscale.png).
- **2D cohesion K=10**: Categories separate (sep=24.9, sil=0.173) but samples per category show limited diversity (10×10 grid). intra_l2≈14. See [`results/020_mnist_gn_sweep/mnist_2d_k10_cohesion.png`](results/020_mnist_gn_sweep/mnist_2d_k10_cohesion.png).

No quantitative comparison metric vs BatchNorm (FID not computed). Visually comparable quality.

**Decision:** GroupNorm is a safe default for conv-simple. Cohesion K=10 separates categories but within-category diversity remains limited (same open problem as 004).

---

### 021 · residual_cohesion_toy

**H:** Residual cohesion (sequential centroid subtraction, Gram-Schmidt-like) forces L=2 categoricals to capture orthogonal variation axes, unlike factorial cohesion where both factors collapse to the same direction. Test on two_moons and two_spirals with L=2, K=2, cohesion_strength ∈ {0.05, 0.1, 0.2}.

**Outcome:**

**two_moons** (L=2, K=2):
- Both factorial and residual work at s=0.05 and s=0.1: c0 splits top/bottom moon, c1 splits left/right halves. The two moons have natural orthogonal structure (two arms + position along arm), so factorial doesn't need help.
- s=0.2 factorial: cohesion too strong, colors disappear (base drift overwhelmed).
- s=0.2 residual: still works — residual normalization makes it more robust to high strength.

**two_spirals** (L=2, K=2):
- **factorial s=0.05/0.1**: c0 splits spiral arms ✓, but c1 ALSO splits spiral arms — redundant, both factors capture the same direction.
- **residual s=0.1**: c0 splits spiral arms, c1 splits inner/outer within each arm ✓ — orthogonal! This is the key result.
- residual s=0.05: c0 works, c1 too weak to organize.
- residual s=0.2: c0 works, c1 collapsed (one color dominates).

**Decision:** Residual cohesion works — forces orthogonal factorization on spirals where factorial fails. Sweet spot is narrow (s=0.1 only). Next: test on more toys.

**Part 2 — more toys** (s=0.1, residual vs factorial):
- **checkerboard** L=2, K=2: c0→rows, c1→columns (or vice versa). Perfect 2×2 factorial.
- **eight_gaussians** L=2, K=3: two ternary factors, 3×3=9 cells to tile 8 modes.
- **four_circles** L=2, K=2: c0→inner/outer pair, c1→within-pair split.
