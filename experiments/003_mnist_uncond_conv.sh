#!/bin/bash
#SBATCH --job-name=003_mnist_uncond_conv
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/003_mnist_uncond_conv/slurm_%j.out
#SBATCH --error=outputs/003_mnist_uncond_conv/slurm_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/003_mnist_uncond_conv

uv run python -m dae.train \
  --config configs/mnist_uncond_conv.yaml \
  --drift.mode=base \
  --categorical.n_classes=1 \
  --training.steps=50000 \
  --logging.output_dir=outputs/003_mnist_uncond_conv

echo "Done."
