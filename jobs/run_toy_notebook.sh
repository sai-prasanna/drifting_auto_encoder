#!/bin/bash
#SBATCH --job-name=dae_toy_notebook
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/toy_notebook_%j.out
#SBATCH --error=jobs/logs/toy_notebook_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs

# Replicate notebook cohesion experiments with exact hparams

echo "=== two_moons K=2 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=two_moons \
  --categorical.n_classes=2 \
  --drift.mode=cohesion \
  --drift.temperatures=0.05 \
  --drift.feature_space=raw \
  --cohesion.cohesion_strength=0.10 \
  --cohesion.separation_strength=0.0 \
  --training.steps=5000 \
  --logging.output_dir=outputs/toy_notebook/two_moons

echo "=== checkerboard K=8 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=checkerboard \
  --categorical.n_classes=8 \
  --drift.mode=cohesion \
  --drift.temperatures=0.05 \
  --drift.feature_space=raw \
  --cohesion.cohesion_strength=0.10 \
  --cohesion.separation_strength=0.0 \
  --training.steps=5000 \
  --logging.output_dir=outputs/toy_notebook/checkerboard

echo "=== four_circles K=4 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=four_circles \
  --categorical.n_classes=4 \
  --drift.mode=cohesion \
  --drift.temperatures=0.05 \
  --drift.feature_space=raw \
  --cohesion.cohesion_strength=0.10 \
  --cohesion.separation_strength=0.0 \
  --training.steps=5000 \
  --logging.output_dir=outputs/toy_notebook/four_circles

echo "=== eight_gaussians K=8 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=eight_gaussians \
  --categorical.n_classes=8 \
  --drift.mode=cohesion \
  --drift.temperatures=0.05 \
  --drift.feature_space=raw \
  --cohesion.cohesion_strength=0.10 \
  --cohesion.separation_strength=0.0 \
  --training.steps=5000 \
  --logging.output_dir=outputs/toy_notebook/eight_gaussians

echo "=== two_moons K=2 WTA ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=two_moons \
  --categorical.n_classes=2 \
  --drift.mode=wta \
  --drift.temperatures=0.05 \
  --drift.feature_space=raw \
  --training.steps=3000 \
  --logging.output_dir=outputs/toy_notebook/two_moons_wta

echo "=== eight_gaussians K=8 WTA ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=eight_gaussians \
  --categorical.n_classes=8 \
  --drift.mode=wta \
  --drift.temperatures=0.05 \
  --drift.feature_space=raw \
  --training.steps=3000 \
  --logging.output_dir=outputs/toy_notebook/eight_gaussians_wta

echo "Done."
