#!/bin/bash
#SBATCH --job-name=dae_toy_multitemp
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/toy_multitemp_%j.out
#SBATCH --error=jobs/logs/toy_multitemp_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs

# Test multi-temp [0.05,0.5,2.0] + normalize_each_V=true
# Key hypothesis: large T=2.0 rescues dead kernels for distant modes (eight_gaussians)

echo "=== eight_gaussians K=8 cohesion multi-temp ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=eight_gaussians \
  --categorical.n_classes=8 \
  --drift.mode=cohesion \
  --drift.temperatures=0.05,0.5,2.0 \
  --drift.normalize_each_V=true \
  --drift.feature_space=raw \
  --cohesion.cohesion_strength=0.10 \
  --cohesion.separation_strength=0.0 \
  --training.steps=5000 \
  --logging.output_dir=outputs/toy_multitemp/eight_gaussians_cohesion

echo "=== eight_gaussians K=8 WTA multi-temp ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=eight_gaussians \
  --categorical.n_classes=8 \
  --drift.mode=wta \
  --drift.temperatures=0.05,0.5,2.0 \
  --drift.normalize_each_V=true \
  --drift.feature_space=raw \
  --training.steps=5000 \
  --logging.output_dir=outputs/toy_multitemp/eight_gaussians_wta

echo "=== two_moons K=1 uncond multi-temp ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=two_moons \
  --categorical.n_classes=1 \
  --drift.mode=wta \
  --drift.temperatures=0.05,0.5,2.0 \
  --drift.normalize_each_V=true \
  --drift.feature_space=raw \
  --training.steps=3000 \
  --logging.output_dir=outputs/toy_multitemp/two_moons_uncond

echo "=== eight_gaussians K=1 uncond multi-temp ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=eight_gaussians \
  --categorical.n_classes=1 \
  --drift.mode=wta \
  --drift.temperatures=0.05,0.5,2.0 \
  --drift.normalize_each_V=true \
  --drift.feature_space=raw \
  --training.steps=3000 \
  --logging.output_dir=outputs/toy_multitemp/eight_gaussians_uncond

echo "Done."
