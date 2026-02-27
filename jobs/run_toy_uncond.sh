#!/bin/bash
#SBATCH --job-name=dae_toy_uncond
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/toy_uncond_%j.out
#SBATCH --error=jobs/logs/toy_uncond_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs

# Unconditional base drifting on all toy datasets
# T=0.1: equivalent to notebook's T=0.05 for [-1,1]^2 data, scaled for our std-normed data
for dataset in two_moons checkerboard four_circles eight_gaussians pinwheel two_spirals; do
  echo "=== uncond ${dataset} ==="
  uv run python -m dae.train \
    --config configs/toy_base.yaml \
    --data.dataset=${dataset} \
    --categorical.n_classes=1 \
    --drift.mode=base \
    --drift.temperatures=0.1 \
    --drift.feature_space=raw \
    --training.steps=10000 \
    --logging.output_dir=outputs/toy_uncond/${dataset}
done

echo "Done."
