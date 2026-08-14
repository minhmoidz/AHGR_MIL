#!/bin/bash
# Multi-backbone Process 2: ACMIL, Focal Loss, & Epsilon Ablation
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

OUTPUT_DIR="${ROOT}/results/candidate_e/multi_backbone"
mkdir -p "${OUTPUT_DIR}"

echo "=========================================="
echo "Starting Process 2 (ACMIL, Focal, Epsilon Ablation)"
echo "=========================================="

# 1. ACMIL CE
echo "[P2 - 1/4] Running ACMIL CE..."
${PYTHON} "${ROOT}/ACMIL/ACMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/ACMIL/fold${FOLD}/CE" \
    --epoch "${EPOCHS}" \
    --ls 0.0 \
    --seed "${SEED}"

# 2. ACMIL LS
echo "[P2 - 2/4] Running ACMIL LS (eps=0.05)..."
${PYTHON} "${ROOT}/ACMIL/ACMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/ACMIL/fold${FOLD}/LS" \
    --epoch "${EPOCHS}" \
    --ls 0.05 \
    --seed "${SEED}"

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
echo "Process 2 (ACMIL, Focal, Epsilon Ablation) COMPLETE!"
echo "=========================================="
