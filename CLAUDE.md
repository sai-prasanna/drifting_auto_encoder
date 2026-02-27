# Project
1. Use uv to manage the project.
2. Run precommit hooks before commiting and fix any linting errors.

# Experiment protocol
1. Pick next NNN (check `ls experiments/`), create `experiments/NNN_name.sh`
2. Set `--logging.output_dir=outputs/NNN_name` and `#SBATCH --output outputs/NNN_name/slurm_%j.out`
3. Add a section to `README.md`: **H:** (hypothesis) before running, **Outcome** + **Decision** after
4. Submit: `sbatch experiments/NNN_name.sh`, record job ID in README
5. Commit: `git commit -m "NNN: <one-line outcome>"`
6. Partitions: `2080-galvani` for toy + conv. `a100-galvani` for DIT only.

# Running
- Training: `uv run python -m dae.train --config configs/<name>.yaml [section.field=value ...]`
- Sample grid: `uv run python scripts/sample_grid.py --checkpoint <ckpt> --config <cfg> --n_per_class 32 --out <out.png>`

# Key design decisions
- `feature_space: l2` required for MNIST (background pixels std≈1e-8 → dead kernels without L2-norm).
- Temperature: T=0.1 for toy (std-normalised 2D), T=0.2 for MNIST (L2-normalised, dist ∈ [0,2]).
- WTA V− uses global K_B over all gen, not per-class — avoids N_neg >> N_pos imbalance with joint K_B.
- Within-class collapse is an open problem for K>1: once gen_c cluster at one point, V− gradient vanishes.
