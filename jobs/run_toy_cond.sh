#!/bin/bash
#SBATCH --job-name=dae_toy_cond
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/toy_cond_%j.out
#SBATCH --error=jobs/logs/toy_cond_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs

# WTA: K matches number of natural modes, T=0.1, 10k steps

echo "=== two_moons K=2 WTA ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=two_moons \
  --categorical.n_classes=2 \
  --drift.mode=wta \
  --drift.temperatures=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/two_moons_wta

echo "=== checkerboard K=4 WTA ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=checkerboard \
  --categorical.n_classes=4 \
  --drift.mode=wta \
  --drift.temperatures=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/checkerboard_wta

echo "=== four_circles K=4 WTA ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=four_circles \
  --categorical.n_classes=4 \
  --drift.mode=wta \
  --drift.temperatures=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/four_circles_wta

echo "=== eight_gaussians K=8 WTA ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=eight_gaussians \
  --categorical.n_classes=8 \
  --drift.mode=wta \
  --drift.temperatures=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/eight_gaussians_wta

echo "=== pinwheel K=5 WTA ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=pinwheel \
  --categorical.n_classes=5 \
  --drift.mode=wta \
  --drift.temperatures=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/pinwheel_wta

echo "=== two_moons K=2 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=two_moons \
  --categorical.n_classes=2 \
  --drift.mode=cohesion \
  --drift.temperatures=0.1 \
  --cohesion.cohesion_strength=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/two_moons_cohesion

echo "=== checkerboard K=4 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=checkerboard \
  --categorical.n_classes=4 \
  --drift.mode=cohesion \
  --drift.temperatures=0.1 \
  --cohesion.cohesion_strength=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/checkerboard_cohesion

echo "=== four_circles K=4 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=four_circles \
  --categorical.n_classes=4 \
  --drift.mode=cohesion \
  --drift.temperatures=0.1 \
  --cohesion.cohesion_strength=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/four_circles_cohesion

echo "=== eight_gaussians K=8 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=eight_gaussians \
  --categorical.n_classes=8 \
  --drift.mode=cohesion \
  --drift.temperatures=0.1 \
  --cohesion.cohesion_strength=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/eight_gaussians_cohesion

echo "=== pinwheel K=5 cohesion ==="
uv run python -m dae.train \
  --config configs/toy_base.yaml \
  --data.dataset=pinwheel \
  --categorical.n_classes=5 \
  --drift.mode=cohesion \
  --drift.temperatures=0.1 \
  --cohesion.cohesion_strength=0.1 \
  --training.steps=10000 \
  --logging.output_dir=outputs/toy_cond/pinwheel_cohesion

echo "Done."
