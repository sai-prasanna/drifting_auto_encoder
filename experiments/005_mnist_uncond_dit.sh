#!/bin/bash
#SBATCH --job-name=005_mnist_uncond_dit
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/005_mnist_uncond_dit/slurm_%j.out
#SBATCH --error=outputs/005_mnist_uncond_dit/slurm_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/005_mnist_uncond_dit

uv run python -m dae.train \
  --config configs/mnist_uncond_dit.yaml \
  --logging.output_dir=outputs/005_mnist_uncond_dit

echo "Done."
