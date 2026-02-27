#!/bin/bash
#SBATCH --job-name=001_toy_uncond
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/001_toy_uncond/slurm_%j.out
#SBATCH --error=outputs/001_toy_uncond/slurm_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/001_toy_uncond

for dataset in two_moons checkerboard four_circles eight_gaussians pinwheel two_spirals; do
  echo "=== ${dataset} ==="
  uv run python -m dae.train \
    --config configs/toy_base.yaml \
    --data.dataset=${dataset} \
    --categorical.n_classes=1 \
    --drift.mode=base \
    --drift.temperatures=0.1 \
    --drift.feature_space=raw \
    --training.steps=10000 \
    --logging.output_dir=outputs/001_toy_uncond/${dataset}
done

echo "Done."
