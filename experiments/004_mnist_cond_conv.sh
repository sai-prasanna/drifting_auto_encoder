#!/bin/bash
#SBATCH --job-name=004_mnist_cond_conv
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/004_mnist_cond_conv/slurm_%j.out
#SBATCH --error=outputs/004_mnist_cond_conv/slurm_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/004_mnist_cond_conv

echo "=== WTA K=10 ==="
uv run python -m dae.train \
  --config configs/mnist_wta_conv.yaml \
  --training.steps=50000 \
  --logging.output_dir=outputs/004_mnist_cond_conv/wta

echo "=== cohesion K=10 ==="
uv run python -m dae.train \
  --config configs/mnist_cohesion_conv.yaml \
  --training.steps=50000 \
  --logging.output_dir=outputs/004_mnist_cond_conv/cohesion

echo "Done."
