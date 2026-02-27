#!/bin/bash
#SBATCH --job-name=008b_mnist_lat2d
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/008_mnist_latent2d/slurm_%j.out

# Experiment 008b: 2D Gaussian latent → MNIST via conv decoder
# H: A 2D latent decoded to 32×32 images should produce a visible
#    "atlas of digits" — smooth regions of R² mapping to different digits,
#    with similar digits (4/9, 3/8) in adjacent regions.

uv run python -m dae.train --config configs/mnist_latent_2d.yaml
