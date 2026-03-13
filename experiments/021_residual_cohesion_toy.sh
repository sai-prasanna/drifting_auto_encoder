#!/bin/bash
#SBATCH --job-name=021_resid_coh
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/021_residual_cohesion_toy/slurm_%j_%a.out
#SBATCH --array=0-17

# Experiment 021: Residual cohesion — orthogonal multi-categorical directions
#
# Part 1 (jobs 0-11): two_moons + two_spirals, L=2 K=2, strength sweep
#   job = dataset_idx * 6 + mode_idx * 3 + strength_idx
#   dataset 0: two_moons, dataset 1: two_spirals
#   mode 0: cohesion_factorial, mode 1: cohesion_residual
#   strength: 0=0.05, 1=0.1, 2=0.2
#
# Part 2 (jobs 12-17): more toys at s=0.1 only, factorial vs residual
#   12/13: checkerboard   L=2 K=2
#   14/15: eight_gaussians L=3 K=2
#   16/17: four_circles    L=2 K=2

OUTDIR=outputs/021_residual_cohesion_toy

if [ "$SLURM_ARRAY_TASK_ID" -lt 12 ]; then
    # Part 1: strength sweep on moons/spirals
    DATASET_IDX=$(( SLURM_ARRAY_TASK_ID / 6 ))
    REMAINDER=$(( SLURM_ARRAY_TASK_ID % 6 ))
    MODE_IDX=$(( REMAINDER / 3 ))
    S_IDX=$(( REMAINDER % 3 ))

    DATASETS=(two_moons two_spirals)
    DATASET=${DATASETS[$DATASET_IDX]}

    STRENGTHS=(0.05 0.1 0.2)
    COH_S=${STRENGTHS[$S_IDX]}
    N_CAT=2
    N_CLS=2
else
    # Part 2: more toys at s=0.1
    PART2_IDX=$(( SLURM_ARRAY_TASK_ID - 12 ))
    DATASET_IDX=$(( PART2_IDX / 2 ))
    MODE_IDX=$(( PART2_IDX % 2 ))

    DATASETS=(checkerboard eight_gaussians four_circles)
    DATASET=${DATASETS[$DATASET_IDX]}
    COH_S=0.1

    if [ "$DATASET" = "eight_gaussians" ]; then
        N_CAT=2
        N_CLS=3
        COH_S=0.01  # eight_gaussians needs low cohesion (see exp 007)
    else
        N_CAT=2
        N_CLS=2
    fi
fi

if [ "$MODE_IDX" -eq 0 ]; then
    MODE=cohesion_factorial
    MODE_NAME="factorial"
else
    MODE=cohesion_residual
    MODE_NAME="residual"
fi

NAME="${DATASET}_${MODE_NAME}_s${COH_S}"

uv run python -m dae.train \
    --config configs/toy_base.yaml \
    data.dataset=$DATASET \
    model.noise_dim=2 \
    categorical.n_categoricals=$N_CAT \
    categorical.n_classes=$N_CLS \
    drift.mode=$MODE \
    drift.temperatures=0.1 \
    drift.feature_space=raw \
    cohesion.cohesion_strength=$COH_S \
    cohesion.separation_strength=0.0 \
    training.steps=30000 \
    metrics.eval_interval=2000 \
    logging.log_interval=500 \
    logging.viz_interval=5000 \
    logging.save_interval=30000 \
    logging.output_dir=$OUTDIR/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=021_residual_cohesion_toy \
    logging.wandb_name=$NAME
