#!/usr/bin/env bash
# Screen fold_0 only: run all 6 SOTA baselines on TCGA-Lung CANONICAL split, fold_0.
# Skips any method/fold already completed (metrics.json present).
#
# Usage:
#   bash run_sota_canonical_screen.sh [EPOCHS]

EPOCHS=${1:-100}
WORKSPACE="/home/minhtt/Gmmamba_ours"
METHODS=("GMMamba" "ACMIL" "IBMIL" "MambaMIL" "TransMIL" "DSMIL")

for METHOD in "${METHODS[@]}"; do
    M="${WORKSPACE}/results/sota_canonical/${METHOD}/TCGA-Lung/fold_0"
    if [ -f "${M}/metrics.json" ]; then
        echo "[SKIP] ${METHOD} fold_0 already done"
        continue
    fi
    echo "===== [$(date '+%H:%M:%S')] ${METHOD} canonical fold_0 ====="
    bash "${WORKSPACE}/scripts/run/run_one_baseline_lung_canonical.sh" "${METHOD}" "0" "${EPOCHS}"
    echo "===== [$(date '+%H:%M:%S')] ${METHOD} fold_0 done ====="
done
echo "[SCREEN-DONE] Canonical SOTA fold_0 screen finished."