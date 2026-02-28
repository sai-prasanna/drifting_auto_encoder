#!/bin/bash
#SBATCH --job-name=009_varscale
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/009_variance_scaling/slurm_%j_%a.out
#SBATCH --array=0-8

# Experiment 009: Variance-scaled latents
# H: Per-dim prior variance (z_i ~ N(0, σ_i²)) induces coarse-to-fine ordering.
#    High-σ dims capture coarse factors, low-σ dims capture fine variation.
# Test: 2D latent × 3 datasets × 3 scale ratios (1:1, 10:1, 100:1).
# Predict: four_circles → z0(high-σ)=ring, z1(low-σ)=angle.
#          checkerboard → equal-scale factors, asymmetric variance should NOT help.
#          eight_gaussians → z0(high-σ)=angular sector, z1(low-σ)=radial fine.

DATASETS=(four_circles checkerboard eight_gaussians)
# Scale ratios: [σ₀, σ₁] — high σ₀, low σ₁
SCALES=("1.0,1.0" "3.0,0.3" "10.0,0.1")
SCALE_NAMES=("1to1" "10to1" "100to1")

N_DATASETS=${#DATASETS[@]}

SCALE_IDX=$(( SLURM_ARRAY_TASK_ID / N_DATASETS ))
DATASET_IDX=$(( SLURM_ARRAY_TASK_ID % N_DATASETS ))

DATASET=${DATASETS[$DATASET_IDX]}
SCALE=${SCALES[$SCALE_IDX]}
SCALE_NAME=${SCALE_NAMES[$SCALE_IDX]}

echo "=== Dataset: $DATASET, scale: ${SCALE} (${SCALE_NAME}, task $SLURM_ARRAY_TASK_ID) ==="

uv run python -m dae.train \
    --config configs/toy_latent_varscale.yaml \
    data.dataset=$DATASET \
    model.noise_scale=$SCALE \
    logging.output_dir=outputs/009_variance_scaling/${DATASET}_${SCALE_NAME} \
    logging.wandb_project=dae \
    logging.wandb_group=009_variance_scaling \
    logging.wandb_name=${DATASET}_${SCALE_NAME}
