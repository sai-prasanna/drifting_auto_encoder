#!/bin/bash
#SBATCH --job-name=007e_circles20k
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/007_wta_collapse/slurm_circles20k_%j.out
#SBATCH --error=outputs/007_wta_collapse/slurm_circles20k_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder

uv run python -m dae.train \
  --config configs/toy_wta_singletemp.yaml \
  drift.temperatures=0.1 \
  drift.feature_space=raw \
  training.steps=20000 \
  data.batch_size=2048 \
  training.gen_batch_size=2048 \
  data.dataset=four_circles \
  categorical.n_classes=4 \
  drift.mode=cohesion \
  metrics.eval_interval=2000 \
  logging.log_interval=1000 \
  logging.viz_interval=4000 \
  logging.wandb_project=drifting-ae \
  logging.wandb_group=007_wta_collapse \
  logging.wandb_name=four_circles_cohesion_20k \
  logging.output_dir=outputs/007_wta_collapse/four_circles_cohesion_20k
