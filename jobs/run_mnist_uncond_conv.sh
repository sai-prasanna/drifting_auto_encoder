#!/bin/bash
#SBATCH --job-name=dae_mnist_uncond
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/logs/mnist_uncond_conv_%j.out
#SBATCH --error=jobs/logs/mnist_uncond_conv_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs outputs

echo "=== MNIST unconditional conv (mode=base, T=0.2, 50k steps) ==="
uv run python -m dae.train \
  --config configs/mnist_uncond_conv.yaml \
  --drift.mode=base \
  --categorical.n_classes=1 \
  --training.steps=50000

echo "Done."
