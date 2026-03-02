#!/bin/bash
#SBATCH --job-name=012b_2x8g
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/012_toy_hierarchy/slurm_%j_%a.out
#SBATCH --array=0-2

# Experiment 012b: 2x8g offset uniform, 100k steps, 3 variance levels
#
# Best candidates from 20k sweep — now training longer.
#   0: extreme  σ=[1, 0.1, 0.01]  — cleanest z0, z1 too constrained?
#   1: middle   σ=[1, 0.3, 0.03]  — balanced
#   2: generous σ=[1, 0.5, 0.02]  — best within-group z1 loops

OUTDIR=outputs/012_toy_hierarchy

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="2x8g_offset_uniform_extreme_100k"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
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
    NAME="2x8g_offset_uniform_middle_100k"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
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
    NAME="2x8g_offset_uniform_generous_100k"
    uv run python -m dae.train \
        data.dataset=two_eight_gaussians \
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
