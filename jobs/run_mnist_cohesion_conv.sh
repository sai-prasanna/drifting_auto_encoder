#!/bin/bash
#SBATCH --job-name=dae_mnist_coh
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/logs/mnist_cohesion_conv_%j.out
#SBATCH --error=jobs/logs/mnist_cohesion_conv_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs outputs

echo "=== MNIST cohesion K=10 conv (T=0.2, L2, 50k steps) ==="
uv run python -m dae.train \
  --config configs/mnist_cohesion_conv.yaml \
  --training.steps=50000

echo "Done."
