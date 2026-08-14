#!/bin/bash
# Script to run TCGA-Lung LS 5-Fold Confirmatory Experiments (Task 1)
# Each fold runs 50 epochs on GPU cuda with --num-workers 2 for stability.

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

START=${1:-0}
END=${2:-4}

for i in $(seq "$START" "$END"); do
  fold=${FOLDS[$i]}
  seed=${SEEDS[$i]}
  sha=${SHAS[$i]}
  out_dir="/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${fold}/LS"
  baseline_json="/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${fold}/CE/proxy_metrics.json"

  # Skip if already completed 50 epochs and status exists
  if [ -f "${out_dir}/status.json" ] && [ -f "${out_dir}/history.tsv" ]; then
    n_lines=$(wc -l < "${out_dir}/history.tsv" || echo 0)
    if [ "$n_lines" -ge 51 ]; then
      echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Fold ${fold} LS already completed (${n_lines} lines). Skipping..."
      continue
    fi
  fi

  echo "=========================================================="
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting Fold ${fold} LS (Seed ${seed})"
  echo "=========================================================="

  rm -rf "${out_dir}"

  set +e
  python Meta_Ours/train_candidate_e_fold.py \
    --run-id "confirm-lung-fold${fold}-ls" \
    --protocol-id CAL-E-001 \
    --dataset TCGA-Lung --fold "${fold}" --variant LS --seed "${seed}" \
    --stage full_confirmatory \
    --split-csv "/home/minhtt/Gmmamba_ours/splits/TCGA-Lung/fold_${fold}_train_val.csv" \
    --source-split-sha256 "${sha}" \
    --feature-dir /home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features \
    --feature-manifest /home/minhtt/Gmmamba_ours/data/TCGA-Lung/TCGA-Lung_feature_manifest.json \
    --output-dir "${out_dir}" \
    --baseline-metrics "${baseline_json}" \
    --epochs 50 --learning-rate 1e-4 --n-classes 2 --num-subbags 10 --num-workers 2 --device cuda
  set -e

  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Finished Fold ${fold} LS"
done

echo "All LS folds in range $START..$END completed processing!"

set +e
python3 /home/minhtt/Gmmamba_ours/scripts/auto_evaluate_all.py
set -e
