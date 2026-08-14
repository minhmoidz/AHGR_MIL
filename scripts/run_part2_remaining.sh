#!/bin/bash
# Process 2 remaining: Focal Loss & Epsilon Ablation
set -euo pipefail

PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
DATASET="${1:-TCGA-ESCA}"
FOLD="${2:-0}"
SEED=$((42 + FOLD))
EPOCHS=50

ROOT="/home/minhtt/Gmmamba_ours"
SPLIT_CSV="${ROOT}/splits/${DATASET}/fold_${FOLD}.csv"
FEATURE_DIR="${ROOT}/data/${DATASET}/features"
if [ ! -d "${FEATURE_DIR}" ]; then
    if [ -d "${ROOT}/data/${DATASET}/all_features" ]; then
        FEATURE_DIR="${ROOT}/data/${DATASET}/all_features"
    fi
fi

# 3. Focal Loss Baseline (MambaMIL)
echo "[P2 - 3/4] Running Focal Loss (MambaMIL)..."
bash "${ROOT}/scripts/run/run_candidate_e_v2.sh" \
    --run-id "focal_esca_fold0" \
    --stage "proxy_a" \
    --variant "FOCAL" \
    --protocol-id "TRC-CAL-E-001" \
    --dataset "${DATASET}" \
    --fold "${FOLD}" \
    --seed "${SEED}" \
    --epochs "${EPOCHS}" \
    --split-csv "${SPLIT_CSV}" \
    --feature-dir "${FEATURE_DIR}"

# 4. Epsilon Ablation Study
echo "[P2 - 4/4] Running Epsilon Ablation Study..."
${PYTHON} "${ROOT}/scripts/run_epsilon_ablation.py"

echo "=========================================="
echo "Process 2 COMPLETE!"
echo "=========================================="
