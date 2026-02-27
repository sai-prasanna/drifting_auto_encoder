#!/bin/bash
#SBATCH --job-name=007c_spirals
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/007_wta_collapse/slurm_spirals_%j.out
#SBATCH --error=outputs/007_wta_collapse/slurm_spirals_%j.err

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

# two_spirals K=2
for mode in wta wta_repel wta_soft wta_local cohesion; do
  name="two_spirals_${mode}"
  echo "=== $name (K=2) ==="
  uv run python -m dae.train \
    $COMMON \
    data.dataset=two_spirals \
    categorical.n_classes=2 \
    drift.mode=$mode \
    logging.wandb_name=$name \
    logging.output_dir=outputs/007_wta_collapse/$name
done

echo "Done."
