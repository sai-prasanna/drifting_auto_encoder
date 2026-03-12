#!/bin/bash
#SBATCH --job-name=015_dsp_base
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/015_dsprites_base/slurm_%j_%a.out
#SBATCH --array=0-5

# Experiment 015: Fix base drift on dSprites
#
# Root cause of prior failures (013): dSprites loaded as {-1,+1} binary.
# 93% background pixels → after L2 norm all features collapse to one direction
# (dot=0.957±0.003 with mean). Almost zero discriminative signal.
# Fix: load dSprites in [0,1] (background=0 contributes nothing to L2 norm,
# only sprite pixels matter → features spread out, dot=0.264±0.054).
# Decoder uses Sigmoid to match [0,1] output range.
#
# Temperature calibration for [0,1] dSprites:
#   data-data dist: mean=1.20, std=0.30
#   T=0.5: kernel mean≈0.11 (~9 eff. neighbours)  ← expect to work
#   T=1.0: kernel mean≈0.32 (~3 eff. neighbours)  ← broader, test
#   T=0.2: kernel mean≈0.01 (sparse, likely dead)  ← control
#
# Array layout (6 jobs):
#   0: 2D uniform, T=0.5,  50k steps
#   1: 2D uniform, T=1.0,  50k steps
#   2: 2D uniform, T=0.2,  50k steps  (control — expect failure)
#   3: 5D varscale, T=0.5, 100k steps
#   4: 5D varscale, T=1.0, 100k steps
#   5: 2D uniform, T=0.5,  100k steps (longer training)

OUTDIR=outputs/015_dsprites_base

NOISE_DIMS=(2     2     2     5                         5                         2    )
TEMPS=(     0.5   1.0   0.2   0.5                       1.0                       0.5  )
SCALES=(    ""    ""    ""    "10.0,5.0,2.0,1.0,0.5"    "10.0,5.0,2.0,1.0,0.5"   ""   )
STEPS=(     50000 50000 50000 100000                    100000                    100000)
NAMES=(     dsp_2d_T0.5  dsp_2d_T1.0  dsp_2d_T0.2_ctrl  dsp_5d_T0.5  dsp_5d_T1.0  dsp_2d_T0.5_100k)

I=${SLURM_ARRAY_TASK_ID}
NAME=${NAMES[$I]}
NDIM=${NOISE_DIMS[$I]}
T=${TEMPS[$I]}
SCALE=${SCALES[$I]}
S=${STEPS[$I]}

# Always pass noise_scale (empty string clears the 5-element default from the base config)
SCALE_ARG="model.noise_scale=$SCALE"

uv run python -m dae.train \
    --config configs/dsprites_latent5d.yaml \
    model.arch=conv-simple \
    model.noise_dim=$NDIM \
    model.final_activation=sigmoid \
    $SCALE_ARG \
    drift.mode=base \
    drift.temperatures=$T \
    drift.feature_space=l2 \
    training.steps=$S \
    metrics.eval_interval=5000 \
    logging.log_interval=500 \
    logging.viz_interval=5000 \
    logging.save_interval=$S \
    logging.output_dir=$OUTDIR/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=015_dsprites_base \
    logging.wandb_name=$NAME
