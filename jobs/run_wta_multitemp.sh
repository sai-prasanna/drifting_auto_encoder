#!/bin/bash
#SBATCH --job-name=dae_wta_multitemp
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/logs/wta_multitemp_%j.out
#SBATCH --error=jobs/logs/wta_multitemp_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs

uv run python -m dae.train --config configs/mnist_wta_conv_multitemp.yaml
