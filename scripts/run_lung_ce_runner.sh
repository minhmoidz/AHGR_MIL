#!/bin/bash
set -euo pipefail

# Script to run TCGA-Lung CE 5-Fold Confirmatory Experiments sequentially & robustly
# Each fold runs 50 epochs on GPU cuda with --num-workers 2 to avoid memory/IPC worker overload.

export PYTHONPATH="/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
cd /home/minhtt/Gmmamba_ours

FOLDS=(0 1 2 3 4)
SEEDS=(42 43 44 45 46)
SHAS=(
  "97d89c3ec728b948fd6859e3986fdcff1718dd3d96f5d6c27205e77857099523"
  "dba70101fb8b689b07ff898db515ca901b7ee584f4a7898202c1799910e8c287"
  "0bb0f18a2f0b4afba50312a810189b72699b065b3a30240f53acf3d95b84ff6f"
  "ab040b5251c486289f1d23454026ade518848324166f5022431fb200224401de"
  "35bb717bd475ac997a113fefdc168ce3f789e6d2ba6c6ff6c122c58e60370fa8"
)

# Allow passing start_idx and end_idx as arguments (e.g. 0 2 or 3 4)
START=${1:-0}
END=${2:-4}

for i in $(seq "$START" "$END"); do
  fold=${FOLDS[$i]}
  seed=${SEEDS[$i]}
  sha=${SHAS[$i]}
  out_dir="/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${fold}/CE"

  echo "=========================================================="
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting Fold ${fold} (Seed ${seed})"
  echo "=========================================================="

  rm -rf "${out_dir}"

  python Meta_Ours/train_candidate_e_fold.py \
    --run-id "confirm-lung-fold${fold}-ce" \
    --protocol-id CAL-E-001 \
    --dataset TCGA-Lung --fold "${fold}" --variant CE --seed "${seed}" \
    --stage full_confirmatory \
    --split-csv "/home/minhtt/Gmmamba_ours/splits/TCGA-Lung/fold_${fold}_train_val.csv" \
    --source-split-sha256 "${sha}" \
    --feature-dir /home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features \
    --feature-manifest /home/minhtt/Gmmamba_ours/data/TCGA-Lung/TCGA-Lung_feature_manifest.json \
    --output-dir "${out_dir}" \
    --epochs 50 --learning-rate 1e-4 --n-classes 2 --num-subbags 10 --num-workers 2 --device cuda

  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Finished Fold ${fold}"
done

echo "All folds in range $START..$END completed successfully!"
