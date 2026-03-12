#!/bin/bash
#SBATCH --job-name=016_dsp_32d
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/016_dsprites_32d/slurm_%j_%a.out
#SBATCH --array=0-3

# Experiment 016: Full dSprites, 32D Gaussian noise, base drift, temperature sweep
#
# Motivation: 2D Gaussian noise (015) may be too low-capacity to represent the
# full diversity of dSprites (5 factors of variation). 32D gives the generator
# enough capacity. No variance scaling — uniform unit Gaussian.
#
# Key question: does very cold T (≈ nearest-neighbor) avoid the blob-averaging
# problem seen at moderate T? With T=0.01 the softmax is essentially hard-NN
# assignment → gen moves toward single nearest data point → sharper images.
# Job 3: multi-temp [0.02, 0.05, 0.2] — same combo used for MNIST, sums V fields.
#
# Temperature calibration for [0,1] dSprites L2-norm (data-data dist mean=1.20):
#   T=0.01: hard NN (1 effective neighbour) — sharp but slow convergence risk
#   T=0.10: ~10 eff. neighbours — moderate blurring
#   T=0.20: ~100 eff. neighbours — same as MNIST baseline
#   [0.02,0.05,0.2]: multi-scale sum
#
# Array layout (4 jobs):
#   0: 32D uniform, T=0.01              (hard NN — expect sharpest)
#   1: 32D uniform, T=0.10              (moderate)
#   2: 32D uniform, T=0.20              (MNIST-style baseline)
#   3: 32D uniform, T=[0.02,0.05,0.2]  (multi-temp)

OUTDIR=outputs/016_dsprites_32d

TEMPS=( 0.01           0.10           0.20           0.02,0.05,0.2           )
NAMES=( dsp_32d_T0.01  dsp_32d_T0.10  dsp_32d_T0.20  dsp_32d_mt0.02_0.05_0.2 )

I=${SLURM_ARRAY_TASK_ID}
NAME=${NAMES[$I]}
T=${TEMPS[$I]}

uv run python -m dae.train \
    --config configs/dsprites_latent5d.yaml \
    model.arch=conv-simple \
    model.noise_dim=32 \
    model.noise_dist=normal \
    model.noise_scale= \
    model.final_activation=sigmoid \
    drift.mode=base \
    drift.temperatures=$T \
    drift.feature_space=l2 \
    training.steps=50000 \
    metrics.eval_interval=5000 \
    logging.log_interval=500 \
    logging.viz_interval=5000 \
    logging.save_interval=50000 \
    logging.output_dir=$OUTDIR/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=016_dsprites_32d \
    logging.wandb_name=$NAME
