#!/bin/bash
#SBATCH --job-name=014_sil_toy
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/014_silhouette_toy/slurm_%j_%a.out
#SBATCH --array=0-24

# Experiment 014: Silhouette score validation on toy datasets
#
# Hypothesis: silhouette score should peak at the "natural" cluster count K
# for each toy dataset, and drop for over/under-segmentation.
#   two_moons:     natural K=2 (two crescents)
#   four_circles:  natural K=4 (four rings) — 50k steps
#   checkerboard:  natural K=4 (four filled squares in 2×2 layout)
#   two_spirals:   natural K=2 (two interleaved spirals)
#   pinwheel:      natural K=6 (six arms; K=5 close second)
#
# Array layout: job = dataset_idx*5 + k_idx
#   dataset_idx: 0=two_moons 1=four_circles 2=checkerboard
#                3=two_spirals 4=pinwheel
#   k_idx:       0→K=2  1→K=3  2→K=4  3→K=5  4→K=6
#
# Mode: cohesion — kernel-weighted same-class attraction.
# noise_dim=2: 2D Gaussian noise.

OUTDIR=outputs/014_silhouette_toy

DATASETS=(two_moons four_circles checkerboard two_spirals pinwheel)
KS=(2 3 4 5 6)

D_IDX=$(( SLURM_ARRAY_TASK_ID / 5 ))
K_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))

DATASET=${DATASETS[$D_IDX]}
K=${KS[$K_IDX]}
NAME="${DATASET}_k${K}"

# four_circles needs more steps to converge
if [ "$DATASET" = "four_circles" ]; then
    STEPS=50000
else
    STEPS=30000
fi

uv run python -m dae.train \
    --config configs/toy_base.yaml \
    data.dataset=$DATASET \
    model.noise_dim=2 \
    categorical.n_classes=$K \
    drift.mode=cohesion \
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
    logging.wandb_group=014_silhouette_toy \
    logging.wandb_name=$NAME
