#!/bin/bash
# Retrain all methods on TCGA-ESCA 156-slide UNI2-h splits.
# Results go to results/<METHOD>/TCGA-ESCA/fold_<N>/ (same paths as before,
# so paper scripts pick up the new numbers automatically).
# Old results are backed up to results/<METHOD>/TCGA-ESCA-152/
#
# Jobs run SEQUENTIALLY (one fold at a time) to avoid GPU OOM.
# All methods use the gmmamba conda env.

set -eo pipefail
BASE=/home/minhtt/Gmmamba_ours
EPOCH=100
LOGDIR="${BASE}/results/retrain_156_logs"
mkdir -p "$LOGDIR"

BASELINES=(GMMamba MambaMIL TransMIL ACMIL DSMIL IBMIL)
OURS_CONFIG="v_temp2_cga_ls_cls"

# ── backup old ESCA results ──────────────────────────────────────────────────
echo "[$(date '+%H:%M:%S')] Backing up old TCGA-ESCA results..."
for METHOD in "${BASELINES[@]}"; do
    SRC="${BASE}/results/${METHOD}/TCGA-ESCA"
    DST="${BASE}/results/${METHOD}/TCGA-ESCA-152"
    if [ -d "$SRC" ] && [ ! -d "$DST" ]; then
        cp -r "$SRC" "$DST"
        echo "  Backed up ${METHOD}/TCGA-ESCA → TCGA-ESCA-152"
    fi
done
SRC="${BASE}/results/Ours-GMMamba/TCGA-ESCA"
DST="${BASE}/results/Ours-GMMamba/TCGA-ESCA-152"
if [ -d "$SRC" ] && [ ! -d "$DST" ]; then
    cp -r "$SRC" "$DST"
    echo "  Backed up Ours-GMMamba/TCGA-ESCA → TCGA-ESCA-152"
fi
echo "[$(date '+%H:%M:%S')] Backup done."

# ── clear stale logs from previous (failed) run ──────────────────────────────
echo "[$(date '+%H:%M:%S')] Clearing old retrain logs..."
rm -f "${LOGDIR}"/*.log
echo "[$(date '+%H:%M:%S')] Logs cleared."

# ── helpers ──────────────────────────────────────────────────────────────────
run_baseline_fold() {
    local METHOD=$1
    local FOLD=$2
    local LOG="${LOGDIR}/${METHOD}_fold${FOLD}.log"
    echo "[$(date '+%H:%M:%S')] START ${METHOD} fold ${FOLD}" | tee "$LOG"
    bash "${BASE}/run_one_baseline_esca.sh" "$METHOD" "$FOLD" "$EPOCH" 2>&1 | tee -a "$LOG"
    echo "[$(date '+%H:%M:%S')] DONE  ${METHOD} fold ${FOLD}" | tee -a "$LOG"
}

run_ours_fold() {
    local FOLD=$1
    local LOG="${LOGDIR}/Ours_fold${FOLD}.log"
    echo "[$(date '+%H:%M:%S')] START Ours fold ${FOLD}" | tee "$LOG"
    conda run -n gmmamba bash "${BASE}/run_ours_gmmamba_dataset.sh" \
        TCGA-ESCA "$FOLD" "$EPOCH" "$OURS_CONFIG" 2>&1 | tee -a "$LOG"
    echo "[$(date '+%H:%M:%S')] DONE  Ours fold ${FOLD}" | tee -a "$LOG"
}

# ── run all folds sequentially ───────────────────────────────────────────────
echo "[$(date '+%H:%M:%S')] Starting sequential retrain on 156-slide TCGA-ESCA splits..."

for METHOD in "${BASELINES[@]}"; do
    for FOLD in 0 1 2 3 4; do
        run_baseline_fold "$METHOD" "$FOLD"
    done
done

for FOLD in 0 1 2 3 4; do
    run_ours_fold "$FOLD"
done

echo "[$(date '+%H:%M:%S')] ALL DONE — check ${LOGDIR}/ for per-fold logs"
