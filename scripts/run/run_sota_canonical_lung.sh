#!/usr/bin/env bash
# Run all SOTA baselines on TCGA-Lung CANONICAL split (5-fold), sequentially.
# Skips any method/fold already completed (metrics.json present).
# MAX_JOBS=1: one GPU process at a time to respect shared GPU.
#
# Usage:
#   bash run_sota_canonical_lung.sh [EPOCHS]

EPOCHS=${1:-100}
WORKSPACE="/home/minhtt/Gmmamba_ours"
METHODS=("GMMamba" "ACMIL" "IBMIL" "MambaMIL" "TransMIL" "DSMIL")

for METHOD in "${METHODS[@]}"; do
    for FOLD in 0 1 2 3 4; do
        M="${WORKSPACE}/results/sota_canonical/${METHOD}/TCGA-Lung/fold_${FOLD}"
        if [ -f "${M}/metrics.json" ]; then
            echo "[SKIP] ${METHOD} fold${FOLD} already done (metrics.json present)"
            continue
        fi
        echo "===== [$(date '+%H:%M:%S')] ${METHOD} canonical fold ${FOLD} ====="
        bash "${WORKSPACE}/scripts/run/run_one_baseline_lung_canonical.sh" "${METHOD}" "${FOLD}" "${EPOCHS}"
        echo "===== [$(date '+%H:%M:%S')] ${METHOD} fold ${FOLD} done ====="
    done
done
echo "[ALL-DONE] Canonical SOTA runner finished."