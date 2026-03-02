#!/bin/bash
#SBATCH --job-name=012_toy_hier
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/012_toy_hierarchy/slurm_%j_%a.out
#SBATCH --array=0-8

# Experiment 012: Toy factorization — 8-gaussians (2D) & hierarchical_blobs (3D)
#
# Hypothesis: Variance scaling forces coarse-to-fine factorization.
#   - 8-gaussians 2D: σ=[1,0.1] should split angular vs intra-blob
#   - hierarchical_blobs 3D: σ=[1,0.3,0.03] should split macro/meso/fine
#   - Equal variance baselines should show entangled latents
#   - Uniform noise should give cleaner factorization than gaussian
#
# Array layout:
#   0: 8g  uniform  equal     σ=[1,1]
#   1: 8g  uniform  varscale  σ=[1,0.1]
#   2: 8g  normal   equal     σ=[1,1]
#   3: 8g  normal   varscale  σ=[1,0.1]
#   4: hier uniform  equal     σ=[1,1,1]
#   5: hier uniform  varscale  σ=[1,0.3,0.03]
#   6: hier normal   equal     σ=[1,1,1]
#   7: hier normal   varscale  σ=[1,0.3,0.03]
#   8: hier normal   extreme   σ=[3,0.3,0.01]  — fixes hierarchy swap

OUTDIR=outputs/012_toy_hierarchy

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="8g_uniform_equal"
    uv run python -m dae.train \
        data.dataset=eight_gaussians \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale= \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  1)
    NAME="8g_uniform_varscale"
    uv run python -m dae.train \
        data.dataset=eight_gaussians \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.1 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  2)
    NAME="8g_normal_equal"
    uv run python -m dae.train \
        data.dataset=eight_gaussians \
        model.noise_dim=2 \
        model.noise_scale= \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  3)
    NAME="8g_normal_varscale"
    uv run python -m dae.train \
        data.dataset=eight_gaussians \
        model.noise_dim=2 \
        model.noise_scale=1,0.1 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  4)
    NAME="hier_uniform_equal"
    uv run python -m dae.train \
        data.dataset=hierarchical_blobs \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale= \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  5)
    NAME="hier_uniform_varscale"
    uv run python -m dae.train \
        data.dataset=hierarchical_blobs \
        model.noise_dim=3 \
        model.noise_dist=uniform \
        model.noise_scale=1,0.3,0.03 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  6)
    NAME="hier_normal_equal"
    uv run python -m dae.train \
        data.dataset=hierarchical_blobs \
        model.noise_dim=3 \
        model.noise_scale= \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  7)
    NAME="hier_normal_varscale"
    uv run python -m dae.train \
        data.dataset=hierarchical_blobs \
        model.noise_dim=3 \
        model.noise_scale=1,0.3,0.03 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
  8)
    NAME="hier_normal_varscale_extreme"
    uv run python -m dae.train \
        data.dataset=hierarchical_blobs \
        model.noise_dim=3 \
        model.noise_scale=3,0.3,0.01 \
        drift.mode=base \
        drift.temperatures=0.1 \
        drift.feature_space=raw \
        categorical.n_classes=1 \
        training.steps=10000 \
        logging.viz_interval=1000 \
        logging.log_interval=200 \
        logging.save_interval=5000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=012_toy_hierarchy \
        logging.wandb_name=$NAME
    ;;
esac
