#!/bin/bash
#SBATCH --job-name=006_wta_diversity
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/006_wta_diversity/slurm_%j.out
#SBATCH --error=outputs/006_wta_diversity/slurm_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/006_wta_diversity

# --- Toy: checkerboard K=4, diversity vs baseline ---
echo "=== toy checkerboard K=4 baseline (no diversity) ==="
uv run python -m dae.train \
  --config configs/toy_wta_singletemp.yaml \
  data.dataset=checkerboard \
  categorical.n_classes=4 \
  drift.temperatures=0.1 \
  drift.feature_space=raw \
  training.steps=5000 \
  logging.output_dir=outputs/006_wta_diversity/toy_baseline

echo "=== toy checkerboard K=4 diversity=0.1 ==="
uv run python -m dae.train \
  --config configs/toy_wta_singletemp.yaml \
  data.dataset=checkerboard \
  categorical.n_classes=4 \
  drift.temperatures=0.1 \
  drift.feature_space=raw \
  drift.diversity_strength=0.1 \
  training.steps=5000 \
  logging.output_dir=outputs/006_wta_diversity/toy_div01

# --- MNIST: WTA K=10, diversity vs baseline ---
echo "=== MNIST WTA K=10 baseline (no diversity) ==="
uv run python -m dae.train \
  --config configs/mnist_wta_conv.yaml \
  training.steps=30000 \
  logging.output_dir=outputs/006_wta_diversity/mnist_baseline

echo "=== MNIST WTA K=10 diversity=0.1 ==="
uv run python -m dae.train \
  --config configs/mnist_wta_conv.yaml \
  drift.diversity_strength=0.1 \
  training.steps=30000 \
  logging.output_dir=outputs/006_wta_diversity/mnist_div01

echo "Done."
