#!/bin/bash
#SBATCH --job-name=020_mnist_gn
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/020_mnist_gn_sweep/slurm_%j_%a.out
#SBATCH --array=0-3

# Experiment 020: MNIST latent sweep with conv-simple + GroupNorm
#
# Hypothesis: GroupNorm avoids BN batch statistics contaminating the latent
# variance structure. Testing 4 latent configs:
#   0: 2D uniform           — atlas baseline (no variance bias)
#   1: 2D varscale [1, 0.1] — coarse/fine hierarchy in 2D
#   2: 3D varscale [1, 0.5, 0.1] — 3-level hierarchy
#   3: cohesion K=10 + 2D gaussian — class-conditional with within-class variation

set -e
OUTDIR=outputs/020_mnist_gn_sweep
mkdir -p $OUTDIR

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="mnist_2d_uniform"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.use_groupnorm=true \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale= \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=020_mnist_gn_sweep \
        logging.wandb_name=$NAME
    ;;
  1)
    NAME="mnist_2d_varscale"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.use_groupnorm=true \
        model.noise_dim=2 \
        model.noise_dist=normal \
        model.noise_scale=1,0.1 \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=020_mnist_gn_sweep \
        logging.wandb_name=$NAME
    ;;
  2)
    NAME="mnist_3d_varscale"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.use_groupnorm=true \
        model.noise_dim=3 \
        model.noise_dist=normal \
        model.noise_scale=1,0.5,0.1 \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=020_mnist_gn_sweep \
        logging.wandb_name=$NAME
    ;;
  3)
    NAME="mnist_2d_k10_cohesion"
    uv run python -m dae.train \
        --config configs/mnist_cohesion_conv.yaml \
        model.arch=conv-simple \
        model.use_groupnorm=true \
        model.noise_dim=2 \
        model.noise_dist=normal \
        model.noise_scale= \
        categorical.n_categoricals=1 \
        categorical.n_classes=10 \
        drift.mode=cohesion \
        drift.temperatures=0.2 \
        drift.intra_repel_strength=0.5 \
        drift.assign_temp=0.5 \
        cohesion.cohesion_strength=0.01 \
        cohesion.separation_strength=0.0 \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=020_mnist_gn_sweep \
        logging.wandb_name=$NAME
    ;;
esac
