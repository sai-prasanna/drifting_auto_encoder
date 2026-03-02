#!/bin/bash
#SBATCH --job-name=011_simple_dec
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/011_simple_decoder/slurm_%j_%a.out
#SBATCH --array=0-4

# Experiment 011: Standard beta-TCVAE decoder (conv-simple) on dSprites
#
# Hypothesis: The DeepConvDecoder (9.3M params) is overparameterized for
# dSprites, allowing mode collapse to one shape. The standard beta-TCVAE
# decoder (0.66M, no FC, all-conv from 1×1) forces the latent to be more
# informative and should produce all 3 shapes.
#
# Array layout:
#   0: dSprites 32D  conv-simple  uncond                    T=0.2
#   1: dSprites 2D   conv-simple  uniform                   T=0.2
#   2: dSprites 5D   conv-simple  σ=[1,1,1,1,1]             T=0.2
#   3: dSprites 5D   conv-simple  σ=[10,5,2,1,0.5]          T=0.2
#   4: dSprites 5D   conv-simple  σ=[5,3,2,1,0.5]           T=0.2

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="simple_32d"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        model.noise_dim=32 \
        model.noise_scale= \
        training.steps=50000 \
        logging.output_dir=outputs/011_simple_decoder/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=011_simple_decoder \
        logging.wandb_name=$NAME
    ;;
  1)
    NAME="simple_2d_uniform"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale= \
        training.steps=50000 \
        logging.output_dir=outputs/011_simple_decoder/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=011_simple_decoder \
        logging.wandb_name=$NAME
    ;;
  2)
    NAME="simple_5d_equal"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        model.noise_scale=1,1,1,1,1 \
        training.steps=50000 \
        logging.output_dir=outputs/011_simple_decoder/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=011_simple_decoder \
        logging.wandb_name=$NAME
    ;;
  3)
    NAME="simple_5d_varscale"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        training.steps=50000 \
        logging.output_dir=outputs/011_simple_decoder/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=011_simple_decoder \
        logging.wandb_name=$NAME
    ;;
  4)
    NAME="simple_5d_varscale_mild"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        model.noise_scale=5,3,2,1,0.5 \
        training.steps=50000 \
        logging.output_dir=outputs/011_simple_decoder/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=011_simple_decoder \
        logging.wandb_name=$NAME
    ;;
esac
