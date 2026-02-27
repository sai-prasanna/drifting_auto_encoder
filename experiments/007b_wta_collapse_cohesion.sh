#!/bin/bash
#SBATCH --job-name=007b_cohesion
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/007_wta_collapse/slurm_cohesion_%j.out
#SBATCH --error=outputs/007_wta_collapse/slurm_cohesion_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p outputs/007_wta_collapse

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

for dataset in two_moons checkerboard four_circles eight_gaussians pinwheel; do
  K=${DATASETS[$dataset]}
  name="${dataset}_cohesion"
  echo "=== $name (K=$K) ==="
  uv run python -m dae.train \
    $COMMON \
    data.dataset=$dataset \
    categorical.n_classes=$K \
    drift.mode=cohesion \
    logging.wandb_name=$name \
    logging.output_dir=outputs/007_wta_collapse/$name
done

echo "Done."
