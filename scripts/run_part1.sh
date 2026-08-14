#!/bin/bash
# Multi-backbone Process 1: TransMIL & DSMIL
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
echo "Starting Process 1 (TransMIL & DSMIL)"
echo "=========================================="

# 1. TransMIL CE
echo "[P1 - 1/4] Running TransMIL CE..."
${PYTHON} "${ROOT}/TransMIL/TransMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/TransMIL/fold${FOLD}/CE" \
    --epoch "${EPOCHS}" \
    --ls 0.0 \
    --seed "${SEED}"

# 2. TransMIL LS
echo "[P1 - 2/4] Running TransMIL LS (eps=0.05)..."
${PYTHON} "${ROOT}/TransMIL/TransMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/TransMIL/fold${FOLD}/LS" \
    --epoch "${EPOCHS}" \
    --ls 0.05 \
    --seed "${SEED}"

# 3. DSMIL CE
echo "[P1 - 3/4] Running DSMIL CE..."
${PYTHON} "${ROOT}/dsmil-wsi/run_esca_uni.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/DSMIL/fold${FOLD}/CE" \
    --epoch "${EPOCHS}" \
    --ls 0.0 \
    --seed "${SEED}"

# 4. DSMIL LS
echo "[P1 - 4/4] Running DSMIL LS (eps=0.05)..."
${PYTHON} "${ROOT}/dsmil-wsi/run_esca_uni.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/DSMIL/fold${FOLD}/LS" \
    --epoch "${EPOCHS}" \
    --ls 0.05 \
    --seed "${SEED}"

echo "=========================================="
echo "Process 1 (TransMIL & DSMIL) COMPLETE!"
echo "=========================================="
