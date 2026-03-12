#!/bin/bash
#SBATCH --job-name=019_coh_fact
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/019_cohesion_factorial_toy/slurm_%j_%a.out
#SBATCH --array=0-14

# Experiment 019: Per-factor marginal cohesion_factorial on toy datasets
#
# Hypothesis: cohesion_factorial (K_B base + per-factor marginal cohesion) gives
# the best of both worlds — coverage from K_B + compactness from cohesion —
# for both single and multi-factor categorical latents.
#
# The key insight: for L independent factors, cohesion should be per-factor
# MARGINAL, not joint.  For L=2, K=2:
#   - c1 cohesion: (c1=0,c2=0) and (c1=0,c2=1) both attract toward c1=0 region
#   - c2 cohesion: (c1=0,c2=0) and (c1=1,c2=0) both attract toward c2=0 region
# This makes each categorical identify a compact "slice" of the data manifold
# while preserving the factorial structure (unlike joint labels = K^L clusters).
#
# Compare vs cohesion (L=1, K=4) as baseline: experiment 014 showed cohesion
# works for single factor; does cohesion_factorial recover this?
#
# Array layout: job = cond*5 + dataset_idx
#   cond 0 (jobs  0-4): L=1, K=4 — cohesion_factorial (= cohesion, baseline check)
#   cond 1 (jobs  5-9): L=2, K=2 — cohesion_factorial, per-factor marginal
#   cond 2 (jobs 10-14): L=2, K=2 — wta_factorial_soft (coverage-only, from exp 018)
#   dataset_idx: 0=two_moons 1=four_circles 2=checkerboard 3=two_spirals 4=pinwheel

OUTDIR=outputs/019_cohesion_factorial_toy

DATASETS=(two_moons four_circles checkerboard two_spirals pinwheel)

COND=$(( SLURM_ARRAY_TASK_ID / 5 ))
D_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
DATASET=${DATASETS[$D_IDX]}

if [ "$COND" -eq 0 ]; then
    N_CAT=1; N_CLS=4; MODE=cohesion_factorial; COND_NAME="L1K4_coh"
elif [ "$COND" -eq 1 ]; then
    N_CAT=2; N_CLS=2; MODE=cohesion_factorial; COND_NAME="L2K2_coh"
else
    N_CAT=2; N_CLS=2; MODE=wta_factorial_soft; COND_NAME="L2K2_wta"
fi

NAME="${DATASET}_${COND_NAME}"

if [ "$DATASET" = "four_circles" ]; then
    STEPS=50000
else
    STEPS=30000
fi

uv run python -m dae.train \
    --config configs/toy_base.yaml \
    data.dataset=$DATASET \
    model.noise_dim=2 \
    categorical.n_categoricals=$N_CAT \
    categorical.n_classes=$N_CLS \
    drift.mode=$MODE \
    drift.temperatures=0.1 \
    drift.feature_space=raw \
    cohesion.cohesion_strength=0.05 \
    cohesion.separation_strength=0.0 \
    training.steps=$STEPS \
    metrics.eval_interval=2000 \
    logging.log_interval=500 \
    logging.viz_interval=5000 \
    logging.save_interval=$STEPS \
    logging.output_dir=$OUTDIR/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=019_cohesion_factorial_toy \
    logging.wandb_name=$NAME
