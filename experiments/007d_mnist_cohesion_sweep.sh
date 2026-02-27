#!/bin/bash
#SBATCH --job-name=007d_coh_sweep
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/007_wta_collapse/slurm_mnist_coh_%j.out
#SBATCH --error=outputs/007_wta_collapse/slurm_mnist_coh_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/007_wta_collapse

COMMON="--config configs/mnist_wta_conv.yaml \
  drift.mode=cohesion \
  training.steps=30000 \
  metrics.eval_interval=5000 \
  logging.log_interval=500 \
  logging.viz_interval=5000 \
  logging.wandb_project=drifting-ae \
  logging.wandb_group=007_wta_collapse"

for coh in 0.05 0.1 0.3 0.5; do
  name="mnist_cohesion_${coh}"
  echo "=== $name ==="
  uv run python -m dae.train \
    $COMMON \
    cohesion.cohesion_strength=$coh \
    logging.wandb_name=$name \
    logging.output_dir=outputs/007_wta_collapse/$name
done

echo "Done."
