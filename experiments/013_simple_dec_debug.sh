#!/bin/bash
#SBATCH --job-name=013_simple_dec
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/013_simple_dec_debug/slurm_%j_%a.out
#SBATCH --array=0-15

# Experiment 013: Simple decoder on MNIST + dSprites temperature sweep
#
# Hypothesis: dSprites generation fails due to dead kernels (T=0.2 too small
# for 4096-dim L2-normed feature space, mean dist ~0.5). The drift field V+≈V-
# → V_total→0, generator stops learning, but decoder never converged.
# Also test MNIST with conv-simple (new: was only tested with conv/conv-deep).
#
# Debug strategy:
#   - MNIST 32×32 (1024-dim) as working baseline comparison
#   - dSprites 64×64: sweep temperatures to find live-kernel regime
#   - Monitor V+/V- norms to pinpoint when/if drift dies
#
# Array layout:
#   0: MNIST   5D varscale [5,2,1,0.5,0.1] conv-simple T=0.2   50k steps
#   1: MNIST   2D uniform  conv-simple T=0.2            50k steps  (atlas)
#   2: dSprites 5D varscale conv-simple T=0.2           50k steps  (repro 011)
#   3: dSprites 5D varscale conv-simple T=0.5           50k steps
#   4: dSprites 5D varscale conv-simple T=1.0           50k steps
#   5: dSprites 5D varscale conv-simple T=0.2           100k steps (longer)
#   6: MNIST   1D Gaussian K=1 base                     50k steps
#   7: MNIST   1D Gaussian K=10 base                    50k steps
#   8: MNIST   1D Gaussian K=10 cohesion                50k steps
#   9: MNIST   1D uniform  K=1 base                     50k steps
#  10: dSprites 2D uniform conv-simple T=0.2            50k steps
#  11: MNIST   4D Gaussian K=10 cohesion strength=0.5   50k steps
#  12: MNIST  16D Gaussian K=10 cohesion strength=0.5   50k steps
#  13: MNIST   4D Gaussian K=10 cohesion strength=0.1   50k steps
#  14: MNIST   4D Gaussian K=10 cohesion strength=0.05  50k steps
#  15: MNIST   4D Gaussian K=10 cohesion strength=0.01  50k steps

OUTDIR=outputs/013_simple_dec_debug

case $SLURM_ARRAY_TASK_ID in
  0)
    NAME="mnist_5d_varscale"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.noise_dim=5 \
        model.noise_scale=5,2,1,0.5,0.1 \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  1)
    NAME="mnist_2d_uniform"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale= \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  2)
    NAME="dsp_5d_T0.2"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        drift.temperatures=0.2 \
        training.steps=50000 \
        logging.viz_interval=2000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  3)
    NAME="dsp_5d_T0.5"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        drift.temperatures=0.5 \
        training.steps=50000 \
        logging.viz_interval=2000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  4)
    NAME="dsp_5d_T1.0"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        drift.temperatures=1.0 \
        training.steps=50000 \
        logging.viz_interval=2000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  5)
    NAME="dsp_5d_T0.2_100k"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        drift.temperatures=0.2 \
        training.steps=100000 \
        logging.viz_interval=5000 \
        logging.log_interval=500 \
        logging.save_interval=50000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  6)
    # 1D continuous Gaussian, no categories — pure 1D traversal
    NAME="mnist_1d_k1"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.noise_dim=1 \
        model.noise_dist=normal \
        model.noise_scale= \
        categorical.n_classes=1 \
        drift.mode=base \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  7)
    # 1D continuous + K=10 categorical, base drift (no cohesion)
    NAME="mnist_1d_k10_base"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.noise_dim=1 \
        model.noise_dist=normal \
        model.noise_scale= \
        categorical.n_classes=10 \
        drift.mode=base \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  8)
    # 1D continuous + K=10 categorical, cohesion drift
    NAME="mnist_1d_k10_cohesion"
    uv run python -m dae.train \
        --config configs/mnist_cohesion_conv.yaml \
        model.arch=conv-simple \
        model.noise_dim=1 \
        model.noise_dist=normal \
        model.noise_scale= \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  9)
    # 1D uniform latent, no categories — compare geometry with 1D Gaussian
    NAME="mnist_1d_uniform_k1"
    uv run python -m dae.train \
        --config configs/mnist_latent_2d.yaml \
        model.arch=conv-simple \
        model.noise_dim=1 \
        model.noise_dist=uniform \
        model.noise_scale= \
        categorical.n_classes=1 \
        drift.mode=base \
        training.steps=50000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  10)
    # dSprites 2D uniform latent — minimal latent, no varscale bias
    NAME="dsp_2d_uniform_T0.2"
    uv run python -m dae.train \
        --config configs/dsprites_latent5d.yaml \
        model.arch=conv-simple \
        model.noise_dim=2 \
        model.noise_dist=uniform \
        model.noise_scale= \
        drift.temperatures=0.2 \
        training.steps=50000 \
        logging.viz_interval=2000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  11)
    # 4D Gaussian + K=10 cohesion — does higher-dim continuous latent help?
    NAME="mnist_4d_k10_cohesion"
    uv run python -m dae.train \
        --config configs/mnist_cohesion_conv.yaml \
        model.arch=conv-simple \
        model.noise_dim=4 \
        model.noise_dist=normal \
        model.noise_scale= \
        training.steps=50000 \
        metrics.eval_interval=5000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  12)
    # 16D Gaussian + K=10 cohesion — richer continuous latent
    NAME="mnist_16d_k10_cohesion"
    uv run python -m dae.train \
        --config configs/mnist_cohesion_conv.yaml \
        model.arch=conv-simple \
        model.noise_dim=16 \
        model.noise_dist=normal \
        model.noise_scale= \
        training.steps=50000 \
        metrics.eval_interval=5000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  13)
    NAME="mnist_4d_k10_coh0.1"
    uv run python -m dae.train \
        --config configs/mnist_cohesion_conv.yaml \
        model.arch=conv-simple \
        model.noise_dim=4 \
        model.noise_dist=normal \
        model.noise_scale= \
        cohesion.cohesion_strength=0.1 \
        training.steps=50000 \
        metrics.eval_interval=5000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  14)
    NAME="mnist_4d_k10_coh0.05"
    uv run python -m dae.train \
        --config configs/mnist_cohesion_conv.yaml \
        model.arch=conv-simple \
        model.noise_dim=4 \
        model.noise_dist=normal \
        model.noise_scale= \
        cohesion.cohesion_strength=0.05 \
        training.steps=50000 \
        metrics.eval_interval=5000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
  15)
    NAME="mnist_4d_k10_coh0.01"
    uv run python -m dae.train \
        --config configs/mnist_cohesion_conv.yaml \
        model.arch=conv-simple \
        model.noise_dim=4 \
        model.noise_dist=normal \
        model.noise_scale= \
        cohesion.cohesion_strength=0.01 \
        training.steps=50000 \
        metrics.eval_interval=5000 \
        logging.viz_interval=5000 \
        logging.log_interval=200 \
        logging.save_interval=25000 \
        logging.output_dir=$OUTDIR/$NAME \
        logging.wandb_project=dae \
        logging.wandb_group=013_simple_dec_debug \
        logging.wandb_name=$NAME
    ;;
esac
