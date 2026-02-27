#!/bin/bash
#SBATCH --job-name=002_toy_cond
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/002_toy_cond/slurm_%j.out
#SBATCH --error=outputs/002_toy_cond/slurm_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/002_toy_cond

for dataset_k in "two_moons:2" "checkerboard:4" "four_circles:4" "eight_gaussians:8" "pinwheel:5"; do
  dataset=${dataset_k%%:*}
  k=${dataset_k##*:}

  for mode in wta cohesion; do
    echo "=== ${dataset} K=${k} ${mode} ==="
    uv run python -m dae.train \
      --config configs/toy_base.yaml \
      --data.dataset=${dataset} \
      --categorical.n_classes=${k} \
      --drift.mode=${mode} \
      --drift.temperatures=0.1 \
      --cohesion.cohesion_strength=0.1 \
      --training.steps=10000 \
      --logging.output_dir=outputs/002_toy_cond/${dataset}_${mode}
  done
done

echo "Done."
