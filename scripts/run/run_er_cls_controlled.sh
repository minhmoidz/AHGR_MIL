#!/bin/bash
# Controlled parallel ablation: +ER+cls (entropy reweighting + class token, no CGA, no LS).
# Max 3 folds at a time to stay within GPU memory.
# Runs ESCA then Lung sequentially in groups.

BASE=/home/minhtt/Gmmamba_ours
CONFIG=er_cls_only
EPOCH=100
LOGDIR="${BASE}/results/parallel_logs_er_cls"
mkdir -p "$LOGDIR"
MASTERLOG="${LOGDIR}/master.log"

run_fold() {
    local DATASET=$1
    local FOLD=$2
    local LOGFILE="${LOGDIR}/${DATASET}_fold${FOLD}.log"
    echo "[$(date '+%H:%M:%S')] START ${DATASET} fold ${FOLD}" | tee "$LOGFILE"
    conda run -n gmmamba bash "${BASE}/run_ours_gmmamba_dataset.sh" \
        "$DATASET" "$FOLD" "$EPOCH" "$CONFIG" \
        >> "$LOGFILE" 2>&1
    local EXIT=$?
    echo "[$(date '+%H:%M:%S')] DONE  ${DATASET} fold ${FOLD} (exit ${EXIT})" | tee -a "$LOGFILE"
    echo "[$(date '+%H:%M:%S')] DONE  ${DATASET} fold ${FOLD} (exit ${EXIT})" >> "$MASTERLOG"
}

export -f run_fold
export BASE CONFIG EPOCH LOGDIR

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTERLOG"; }

# Clear any partial results from previous failed runs
for FOLD in 0 1 2 3 4; do
    MDIR="${BASE}/results/Ours-GMMamba/TCGA-ESCA/fold_${FOLD}/${CONFIG}"
    [ -d "$MDIR" ] && [ ! -f "${MDIR}/metrics.json" ] && rm -rf "$MDIR" && log "Cleared partial ESCA fold $FOLD"
done

# ---- ESCA: group 1 (folds 0,1,2) ----
log "=== ESCA group 1: folds 0,1,2 ==="
run_fold TCGA-ESCA 0 &
run_fold TCGA-ESCA 1 &
run_fold TCGA-ESCA 2 &
wait
log "=== ESCA group 1 done ==="

# ---- ESCA: group 2 (folds 3,4) ----
log "=== ESCA group 2: folds 3,4 ==="
run_fold TCGA-ESCA 3 &
run_fold TCGA-ESCA 4 &
wait
log "=== ESCA group 2 done ==="

log ">>> All ESCA folds complete. Starting Lung..."

# ---- Lung: group 1 (folds 0,1,2) ----
log "=== Lung group 1: folds 0,1,2 ==="
run_fold TCGA-Lung 0 &
run_fold TCGA-Lung 1 &
run_fold TCGA-Lung 2 &
wait
log "=== Lung group 1 done ==="

# ---- Lung: group 2 (folds 3,4) ----
log "=== Lung group 2: folds 3,4 ==="
run_fold TCGA-Lung 3 &
run_fold TCGA-Lung 4 &
wait
log "=== Lung group 2 done ==="

log "ALL DONE. Run: bash ${BASE}/collect_er_cls_results.sh"
