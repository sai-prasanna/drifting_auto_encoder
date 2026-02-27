#!/bin/bash
#SBATCH --job-name=dae_cohesion
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/logs/cohesion_%j.out
#SBATCH --error=jobs/logs/cohesion_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs outputs

uv run python experiments/mnist_cat_wta.py \
    --mode cohesion \
    --K 10 \
    --steps 30000 \
    --batch 2048 \
    --temp 0.2 \
    --device cuda:0 \
    --seed 42 \
    --output outputs/mnist_cohesion_k10_30k.png
