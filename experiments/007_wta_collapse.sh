#!/bin/bash
#SBATCH --job-name=007_wta_collapse
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/007_wta_collapse/slurm_%j.out
#SBATCH --error=outputs/007_wta_collapse/slurm_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/007_wta_collapse

# 4 methods × 5 datasets = 20 runs (~2 min each ≈ 40 min total)
# Compare: separation_score, intra_l2_mean, chamfer

COMMON="--config configs/toy_wta_singletemp.yaml \
  drift.temperatures=0.1 \
  drift.feature_space=raw \
  training.steps=10000 \
  data.batch_size=2048 \
  training.gen_batch_size=2048 \
  metrics.eval_interval=2000 \
  logging.log_interval=500 \
  logging.viz_interval=2000 \
  logging.wandb_project=drifting-ae \
  logging.wandb_group=007_wta_collapse"

declare -A DATASETS
DATASETS[two_moons]=2
DATASETS[checkerboard]=4
DATASETS[four_circles]=4
DATASETS[eight_gaussians]=8
DATASETS[pinwheel]=5

MODES="wta wta_repel wta_soft wta_local"

for dataset in two_moons checkerboard four_circles eight_gaussians pinwheel; do
  K=${DATASETS[$dataset]}
  for mode in $MODES; do
    name="${dataset}_${mode}"
    echo "=== $name (K=$K) ==="
    uv run python -m dae.train \
      $COMMON \
      data.dataset=$dataset \
      categorical.n_classes=$K \
      drift.mode=$mode \
      logging.wandb_name=$name \
      logging.output_dir=outputs/007_wta_collapse/$name
  done
done

echo "Done."
