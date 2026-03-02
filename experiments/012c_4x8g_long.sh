#!/bin/bash
#SBATCH --job-name=012c_4x8g
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/012_toy_hierarchy/slurm_%j_%a.out
#SBATCH --array=0-2

# Experiment 012c: four_eight_gaussians (4 groups × 8 blobs = 32 blobs)
#
# 3D latent, 100k steps, uniform noise.
# Same σ settings as 012b (2x8g best candidates).
# 4 groups in square arrangement — more hierarchical structure than 2x8g.
#
# Array layout:
#   0: σ=[1, 0.1, 0.01]  — extreme
#   1: σ=[1, 0.3, 0.03]  — middle
#   2: σ=[1, 0.5, 0.02]  — generous (best on 2x8g)

OUTDIR=outputs/012_toy_hierarchy

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="4x8g_uniform_extreme_100k"
    uv run python -m dae.train \
        data.dataset=four_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.1,0.01 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=100000 \
        logging.viz_interval=5000 \
        logging.log_interval=500 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  1)
    NAME="4x8g_uniform_middle_100k"
    uv run python -m dae.train \
        data.dataset=four_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.3,0.03 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=100000 \
        logging.viz_interval=5000 \
        logging.log_interval=500 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  2)
    NAME="4x8g_uniform_generous_100k"
    uv run python -m dae.train \
        data.dataset=four_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.5,0.02 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=100000 \
        logging.viz_interval=5000 \
        logging.log_interval=500 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
esac
