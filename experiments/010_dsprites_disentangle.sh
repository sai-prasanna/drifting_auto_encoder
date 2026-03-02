#!/bin/bash
#SBATCH --job-name=010_disentangle
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/010_dsprites_disentangle/slurm_%j_%a.out
#SBATCH --array=0-5

# Experiment 010: Latent disentanglement on dSprites and MNIST
#
# Goals:
#   - Can dSprites generation work at all? (task 3: unconditional baseline)
#   - Does 2D latent naturally factorize dSprites like it did for toy? (tasks 1-2)
#   - Gaussian vs uniform noise: does distribution affect factorization? (tasks 0-2)
#   - Does variance scaling help with 5D? (tasks 4-5, rerun with more time)
#
# Array layout:
#   0: MNIST    2D  uniform  σ=[1,1]              conv-deep 32×32
#   1: dSprites 2D  normal   σ=[1,1]              conv-deep 64×64
#   2: dSprites 2D  uniform  σ=[1,1]              conv-deep 64×64
#   3: dSprites 32D normal   unconditional         conv-deep 64×64
#   4: dSprites 5D  normal   σ=[10,5,2,1,0.5] T=0.1  conv-deep 64×64
#   5: dSprites 5D  normal   σ=[10,5,2,1,0.5] T=0.2  conv-deep 64×64

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="mnist_2d_uniform"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        data.dataset=mnist \
        data.img_size=32 \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale= \
        training.steps=30000 \
        logging.output_dir=outputs/010_dsprites_disentangle/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=010_dsprites_disentangle \
        logging.wandb_name=$NAME
    ;;
  1)
    NAME="dsprites_2d_normal"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.noise_dim=2 \
        model.noise_scale= \
        training.steps=50000 \
        logging.output_dir=outputs/010_dsprites_disentangle/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=010_dsprites_disentangle \
        logging.wandb_name=$NAME
    ;;
  2)
    NAME="dsprites_2d_uniform"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale= \
        training.steps=50000 \
        logging.output_dir=outputs/010_dsprites_disentangle/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=010_dsprites_disentangle \
        logging.wandb_name=$NAME
    ;;
  3)
    NAME="dsprites_uncond_32d"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.noise_dim=32 \
        model.noise_scale= \
        training.steps=50000 \
        logging.output_dir=outputs/010_dsprites_disentangle/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=010_dsprites_disentangle \
        logging.wandb_name=$NAME
    ;;
  4)
    NAME="dsprites_5d_T0.1"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        drift.temperatures=0.1 \
        logging.output_dir=outputs/010_dsprites_disentangle/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=010_dsprites_disentangle \
        logging.wandb_name=$NAME
    ;;
  5)
    NAME="dsprites_5d_T0.2"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        drift.temperatures=0.2 \
        logging.output_dir=outputs/010_dsprites_disentangle/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=010_dsprites_disentangle \
        logging.wandb_name=$NAME
    ;;
esac
