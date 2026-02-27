#!/bin/bash
#SBATCH --job-name=dae_toy_ablation
#SBATCH --partition=2080-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/toy_ablation_%j.out
#SBATCH --error=jobs/logs/toy_ablation_%j.err

cd /mnt/lustre/work/martius/mot244/drifting_auto_encoder
mkdir -p jobs/logs

# dataset:K pairs  (K matches number of natural modes)
DATASETS=(
  "two_moons:2"
  "two_spirals:2"
  "spirals:2"
  "bars:2"
  "checkerboard:4"
  "four_circles:4"
  "pinwheel:5"
  "eight_gaussians:8"
)

# mode: wta or cohesion
MODES=("wta" "cohesion")

# temp config: name, temps, normalize_each_V
declare -A TEMP_VALS=(
  [single]="0.05"
  [multi]="0.05,0.5,2.0"
)
declare -A TEMP_NORM=(
  [single]="false"
  [multi]="true"
)

for entry in "${DATASETS[@]}"; do
  dataset="${entry%%:*}"
  k="${entry##*:}"

  for mode in "${MODES[@]}"; do
    for tname in single multi; do
      temps="${TEMP_VALS[$tname]}"
      norm="${TEMP_NORM[$tname]}"
      outdir="outputs/toy_ablation/${dataset}_${mode}_${tname}"

      echo "=== ${dataset} K=${k} mode=${mode} temps=${tname} ==="
      uv run python -m dae.train \
        --config configs/toy_base.yaml \
        --data.dataset=${dataset} \
        --categorical.n_classes=${k} \
        --drift.mode=${mode} \
        --drift.temperatures=${temps} \
        --drift.normalize_each_V=${norm} \
        --drift.feature_space=raw \
        --logging.output_dir=${outdir}
    done
  done
done

echo "All toy ablations complete."
