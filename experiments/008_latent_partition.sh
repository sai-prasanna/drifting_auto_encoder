#!/bin/bash
#SBATCH --job-name=008_latent
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/008_latent_partition/slurm_%j_%a.out
#SBATCH --array=0-23

# Experiment 008: Low-dim continuous latent → 2D toy data (30k steps)
# H: A smooth MLP f: R^d → R^2 must partition latent space into contiguous
#    regions mapping to distinct modes. Disentanglement from smoothness alone.
# Latent dims: 1,2,3,4 × 6 datasets = 24 runs.

DATASETS=(two_moons eight_gaussians checkerboard two_spirals four_circles pinwheel)
N_DATASETS=${#DATASETS[@]}
LATENT_DIMS=(1 2 3 4)

LATENT_IDX=$(( SLURM_ARRAY_TASK_ID / N_DATASETS ))
DATASET_IDX=$(( SLURM_ARRAY_TASK_ID % N_DATASETS ))

LATENT_DIM=${LATENT_DIMS[$LATENT_IDX]}
DATASET=${DATASETS[$DATASET_IDX]}

echo "=== Dataset: $DATASET, latent_dim: ${LATENT_DIM}D (task $SLURM_ARRAY_TASK_ID) ==="

uv run python -m dae.train \
    --config configs/toy_latent_1d.yaml \
    model.noise_dim=$LATENT_DIM \
    data.dataset=$DATASET \
    logging.output_dir=outputs/008_latent_partition/${DATASET}_${LATENT_DIM}d \
    logging.wandb_project=dae \
    logging.wandb_group=008_latent_partition \
    logging.wandb_name=${DATASET}_latent${LATENT_DIM}d
