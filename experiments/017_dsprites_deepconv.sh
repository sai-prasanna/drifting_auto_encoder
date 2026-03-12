#!/bin/bash
#SBATCH --job-name=017_dsp_deep
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/017_dsprites_deepconv/slurm_%j_%a.out
#SBATCH --array=0-1

# Experiment 017: dSprites conv-deep + 32D Gaussian noise + multi-temp [0.02,0.05,0.2]
#
# 016 results: conv-simple + 32D all failed:
#   T=0.01 — dead (kernel underflow)
#   T=0.10/0.20 — plateau, drift≈0
#   multi-temp [0.02,0.05,0.2] — alive (drift=0.003) but loss plateaus, v+≈v-
#
# Hypothesis: conv-deep has residual blocks and GroupNorm (no BatchNorm collapse).
# More expressive decoder may find a better gradient landscape. Also run longer
# (100k) to allow more time to escape the plateau.
#
# Array layout (2 jobs):
#   0: conv-deep, 32D, [0.02,0.05,0.2], 50k steps
#   1: conv-deep, 32D, [0.02,0.05,0.2], 100k steps

OUTDIR=outputs/017_dsprites_deepconv

STEPS=( 50000                          100000                         )
NAMES=( dsp_deep32d_mt_50k             dsp_deep32d_mt_100k            )

I=${SLURM_ARRAY_TASK_ID}
NAME=${NAMES[$I]}
S=${STEPS[$I]}

uv run python -m dae.train \
    --config configs/dsprites_latent5d.yaml \
    model.arch=conv-deep \
    model.noise_dim=32 \
    model.noise_dist=normal \
    model.noise_scale= \
    model.final_activation=sigmoid \
    drift.mode=base \
    "drift.temperatures=[0.02,0.05,0.2]" \
    drift.feature_space=l2 \
    training.steps=$S \
    metrics.eval_interval=5000 \
    logging.log_interval=500 \
    logging.viz_interval=5000 \
    logging.save_interval=$S \
    logging.output_dir=$OUTDIR/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=017_dsprites_deepconv \
    logging.wandb_name=$NAME
