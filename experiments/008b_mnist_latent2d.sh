#!/bin/bash
#SBATCH --job-name=008b_mnist_lat2d
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/008b_mnist_latent2d/slurm_%j_%a.out
#SBATCH --array=0-2

# Experiment 008b: 2D latent → MNIST with different decoders
# H: Bigger decoders make sharper digits but won't fix the 2D bottleneck.
# Compare: conv (800k), conv-deep (3-5M), DIT-Tiny (26M).
# All use uniform noise for even coverage of the 2D atlas.

CONFIGS=(
    configs/mnist_latent_2d.yaml
    configs/mnist_latent_2d_deep.yaml
    configs/mnist_latent_2d_dit.yaml
)
NAMES=(conv conv_deep dit)

CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}

echo "=== Decoder: $NAME (task $SLURM_ARRAY_TASK_ID) ==="

# DIT needs a100 partition - but try 2080 first (MNIST is small)
uv run python -m dae.train \
    --config $CONFIG \
    model.noise_dist=uniform \
    logging.output_dir=outputs/008b_mnist_latent2d/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=008b_mnist_latent2d \
    logging.wandb_name=mnist_lat2d_$NAME
