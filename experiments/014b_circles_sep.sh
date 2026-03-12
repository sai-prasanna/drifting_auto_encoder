#!/bin/bash
#SBATCH --job-name=014b_circles_sep
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=outputs/014_silhouette_toy/slurm_%j_%a.out
#SBATCH --array=0-3

# Experiment 014b: four_circles K=6, cohesion mode, 200k steps
# Sweep separation_strength: 0.001, 0.01, 0.02, 0.05
# Baseline: 014 four_circles_k6 (sep=0.0, coh=0.05, 50k steps)
#
# Array layout:  0→sep=0.001  1→sep=0.01  2→sep=0.02  3→sep=0.05

SEPS=(0.001 0.01 0.02 0.05)
SEP=${SEPS[$SLURM_ARRAY_TASK_ID]}
NAME="four_circles_k6_sep${SEP}"
OUTDIR=outputs/014_silhouette_toy

uv run python -m dae.train \
    --config configs/toy_base.yaml \
    data.dataset=four_circles \
    model.noise_dim=2 \
    categorical.n_classes=6 \
    drift.mode=cohesion \
    drift.temperatures=0.1 \
    drift.feature_space=raw \
    cohesion.cohesion_strength=0.1 \
    cohesion.separation_strength=$SEP \
    training.steps=200000 \
    metrics.eval_interval=5000 \
    logging.log_interval=1000 \
    logging.viz_interval=10000 \
    logging.save_interval=200000 \
    logging.output_dir=$OUTDIR/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=014_silhouette_toy \
    logging.wandb_name=$NAME
