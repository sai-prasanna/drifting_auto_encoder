#!/bin/bash
#SBATCH --job-name=dae_wta
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/logs/wta_%j.out
#SBATCH --error=jobs/logs/wta_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs outputs

uv run python experiments/mnist_cat_wta.py \
    --mode wta \
    --K 10 \
    --steps 30000 \
    --batch 2048 \
    --temp 0.2 \
    --device cuda:0 \
    --seed 42 \
    --output outputs/mnist_wta_k10_30k.png
