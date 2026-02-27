#!/bin/bash
#SBATCH --job-name=dae_uncond
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/uncond_%j.out
#SBATCH --error=jobs/logs/uncond_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs outputs

uv run python experiments/mnist_cat_wta.py \
    --mode wta \
    --K 1 \
    --steps 50000 \
    --batch 4096 \
    --temp 0.2 \
    --device cuda:0 \
    --seed 42 \
    --output outputs/mnist_uncond_50k.png
