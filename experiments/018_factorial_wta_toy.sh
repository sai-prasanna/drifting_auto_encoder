#!/bin/bash
#SBATCH --job-name=018_fact_soft
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/018_factorial_wta_toy/slurm_%j_%a.out
#SBATCH --array=0-9

# Experiment 018: Soft conditional V+ via wta_factorial_soft on toy datasets
#
# Hypothesis: soft data assignment (softmax over centroid distances) fixes
# WTA's dead-kernel collapse while retaining a principled V=0 equilibrium.
# Test two configurations with equal total cells (4):
#   A) L=1, K=4  (single categorical, same cell count as cohesion in exp 014)
#   B) L=2, K=2  (two independent factors, each K=2)
# B should exploit factorial data structure (e.g. checkerboard's 2x2 grid).
#
# Array layout: job = cond*5 + dataset_idx
#   cond 0 (jobs 0-4): L=1, K=4  — wta_factorial_soft, 1 categorical
#   cond 1 (jobs 5-9): L=2, K=2  — wta_factorial_soft, 2 categoricals
#   dataset_idx: 0=two_moons 1=four_circles 2=checkerboard 3=two_spirals 4=pinwheel

OUTDIR=outputs/018_factorial_wta_toy

DATASETS=(two_moons four_circles checkerboard two_spirals pinwheel)

COND=$(( SLURM_ARRAY_TASK_ID / 5 ))
D_IDX=$(( SLURM_ARRAY_TASK_ID % 5 ))
DATASET=${DATASETS[$D_IDX]}

if [ "$COND" -eq 0 ]; then
    N_CAT=1; N_CLS=4; COND_NAME="L1K4"
else
    N_CAT=2; N_CLS=2; COND_NAME="L2K2"
fi

NAME="${DATASET}_${COND_NAME}"

if [ "$DATASET" = "four_circles" ]; then
    STEPS=50000
else
    STEPS=30000
fi

uv run python -m dae.train \
    --config configs/toy_base.yaml \
    data.dataset=$DATASET \
    model.noise_dim=2 \
    categorical.n_categoricals=$N_CAT \
    categorical.n_classes=$N_CLS \
    drift.mode=wta_factorial_soft \
    drift.assign_temp=0.5 \
    drift.temperatures=0.1 \
    drift.feature_space=raw \
    training.steps=$STEPS \
    metrics.eval_interval=2000 \
    logging.log_interval=500 \
    logging.viz_interval=5000 \
    logging.save_interval=$STEPS \
    logging.output_dir=$OUTDIR/$NAME \
    logging.wandb_project=dae \
    logging.wandb_group=018_factorial_wta_toy \
    logging.wandb_name=$NAME
