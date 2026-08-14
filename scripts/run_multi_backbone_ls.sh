#!/bin/bash
# Multi-backbone Label Smoothing & Focal Loss training script.
# Trains CE and LS variants on TransMIL, DSMIL, and ACMIL backbones + Focal Loss on MambaMIL.
#
# Usage: bash scripts/run_multi_backbone_ls.sh [dataset] [fold]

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
echo "Multi-backbone LS training: ${DATASET} fold ${FOLD}"
echo "Feature dir: ${FEATURE_DIR}"
echo "=========================================="

# 1. TransMIL CE
echo "[1/7] Running TransMIL CE..."
${PYTHON} "${ROOT}/TransMIL/TransMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/TransMIL/fold${FOLD}/CE" \
    --epoch "${EPOCHS}" \
    --ls 0.0 \
    --seed "${SEED}"

# 2. TransMIL LS
echo "[2/7] Running TransMIL LS (eps=0.05)..."
${PYTHON} "${ROOT}/TransMIL/TransMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/TransMIL/fold${FOLD}/LS" \
    --epoch "${EPOCHS}" \
    --ls 0.05 \
    --seed "${SEED}"

# 3. DSMIL CE
echo "[3/7] Running DSMIL CE..."
${PYTHON} "${ROOT}/dsmil-wsi/run_esca_uni.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/DSMIL/fold${FOLD}/CE" \
    --epoch "${EPOCHS}" \
    --ls 0.0 \
    --seed "${SEED}"

# 4. DSMIL LS
echo "[4/7] Running DSMIL LS (eps=0.05)..."
${PYTHON} "${ROOT}/dsmil-wsi/run_esca_uni.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/DSMIL/fold${FOLD}/LS" \
    --epoch "${EPOCHS}" \
    --ls 0.05 \
    --seed "${SEED}"

# 5. ACMIL CE
echo "[5/7] Running ACMIL CE..."
${PYTHON} "${ROOT}/ACMIL/ACMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/ACMIL/fold${FOLD}/CE" \
    --epoch "${EPOCHS}" \
    --ls 0.0 \
    --seed "${SEED}"

# 6. ACMIL LS
echo "[6/7] Running ACMIL LS (eps=0.05)..."
${PYTHON} "${ROOT}/ACMIL/ACMIL/run_esca.py" \
    --fold "${FOLD}" \
    --split_csv "${SPLIT_CSV}" \
    --feature_dir "${FEATURE_DIR}" \
    --output_dir "${OUTPUT_DIR}/ACMIL/fold${FOLD}/LS" \
    --epoch "${EPOCHS}" \
    --ls 0.05 \
    --seed "${SEED}"

# 7. Focal Loss Baseline (MambaMIL)
echo "[7/7] Running Focal Loss (MambaMIL)..."
${PYTHON} "${ROOT}/Meta_Ours/train_candidate_e_fold.py" \
    --variant FOCAL \
    --dataset "${DATASET}" \
    --fold "${FOLD}" \
    --seed "${SEED}" \
    --epochs "${EPOCHS}" \
    --n-classes 2 \
    --split-csv "${SPLIT_CSV}" \
    --feature-dir "${FEATURE_DIR}" \
    --output-dir "${ROOT}/results/candidate_e/focal_proxy/esca_fold0"

echo ""
echo "=========================================="
echo "All multi-backbone and Focal Loss runs complete!"
echo "=========================================="
