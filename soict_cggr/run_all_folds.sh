#!/usr/bin/env bash
# =============================================================================
# run_all_folds.sh — Master runner: CGGR confirmatory protocol, folds 0..4,
# sequential (single GPU). Resume-safe per fold (run_cggr_fold.sh re-runs
# Phase A idempotently and Phase B resumes from last_model.pth when present).
#
# Usage: bash soict_cggr/run_all_folds.sh [FOLDS]   # default "0 1 2 3 4"
# =============================================================================
set -uo pipefail
FOLDS=${FOLDS:-"0 1 2 3 4"}
OUT_ROOT=/mnt/data/minhtt/Gmmamba_ours/results/cggr
LOG=/mnt/data/minhtt/Gmmamba_ours/soict_cggr/master_folds.log

for f in ${FOLDS}; do
    echo "========== MASTER: starting fold ${f} $(date '+%F %T') ==========" >> "${LOG}"
    bash /mnt/data/minhtt/Gmmamba_ours/soict_cggr/run_cggr_fold.sh "${f}" "${OUT_ROOT}" >> "${LOG}" 2>&1
    echo "========== MASTER: fold ${f} finished $(date '+%F %T') ==========" >> "${LOG}"
done
echo "========== MASTER: ALL FOLDS DONE $(date '+%F %T') ==========" >> "${LOG}"
