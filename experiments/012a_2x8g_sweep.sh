#!/bin/bash
#SBATCH --job-name=012a_2x8g
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/012_toy_hierarchy/slurm_%j_%a.out
#SBATCH --array=0-5

# Experiment 012a: two_eight_gaussians (2 offset groups × 8 blobs) variance sweep
#
# 3D latent, 20k steps. Sweep σ ratios with uniform noise,
# plus one gaussian baseline for comparison.
#
# Array layout:
#   0: uniform σ=[1, 0.2, 0.02]
#   1: uniform σ=[1, 0.1, 0.01]  — extreme
#   2: uniform σ=[1, 0.3, 0.03]  — middle
#   3: uniform σ=[1, 0.5, 0.02]  — generous (best from sweep)
#   4: uniform σ=[1, 1, 0.02]    — equal coarse dims
#   5: normal  σ=[1, 0.2, 0.02]  — gaussian baseline

OUTDIR=outputs/012_toy_hierarchy

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="2x8g_offset_uniform"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.2,0.02 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=20000 \
        logging.viz_interval=2000 \
        logging.log_interval=500 \
        logging.save_interval=10000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  1)
    NAME="2x8g_offset_uniform_1_0.1_0.01"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.1,0.01 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=20000 \
        logging.viz_interval=2000 \
        logging.log_interval=500 \
        logging.save_interval=10000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  2)
    NAME="2x8g_offset_uniform_1_0.3_0.03"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.3,0.03 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=20000 \
        logging.viz_interval=2000 \
        logging.log_interval=500 \
        logging.save_interval=10000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  3)
    NAME="2x8g_offset_uniform_1_0.5_0.02"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.5,0.02 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=20000 \
        logging.viz_interval=2000 \
        logging.log_interval=500 \
        logging.save_interval=10000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  4)
    NAME="2x8g_offset_uniform_1_1_0.02"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,1,0.02 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=20000 \
        logging.viz_interval=2000 \
        logging.log_interval=500 \
        logging.save_interval=10000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  5)
    NAME="2x8g_offset_normal"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
        model.noise_dim=3 \
        model.noise_scale=1,0.2,0.02 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=20000 \
        logging.viz_interval=2000 \
        logging.log_interval=500 \
        logging.save_interval=10000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
esac
