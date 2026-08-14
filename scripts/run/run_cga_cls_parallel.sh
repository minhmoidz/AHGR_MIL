#!/bin/bash
# Run GMMamba + CGA + cls ablation: all folds in parallel on single GPU.
# ESCA (5 folds) and Lung (5 folds) launched simultaneously.
# Log per-fold to results/parallel_logs/

BASE=/home/minhtt/Gmmamba_ours
CONFIG=cga_cls_only
EPOCH=100
LOGDIR="${BASE}/results/parallel_logs"
mkdir -p "$LOGDIR"

run_fold() {
    local DATASET=$1
    local FOLD=$2
    local LOGFILE="${LOGDIR}/${DATASET}_fold${FOLD}.log"
    echo "[$(date '+%H:%M:%S')] START ${DATASET} fold ${FOLD}" | tee -a "$LOGFILE"
    conda run -n gmmamba bash "${BASE}/run_ours_gmmamba_dataset.sh" \
        "$DATASET" "$FOLD" "$EPOCH" "$CONFIG" \
        >> "$LOGFILE" 2>&1
    local STATUS=$?
    echo "[$(date '+%H:%M:%S')] DONE  ${DATASET} fold ${FOLD} (exit ${STATUS})" | tee -a "$LOGFILE"
}

export -f run_fold
export BASE CONFIG EPOCH LOGDIR

echo "[$(date '+%H:%M:%S')] Launching all 10 jobs (ESCA x5 + Lung x5)..."

PIDS=()
for FOLD in 0 1 2 3 4; do
    run_fold TCGA-ESCA $FOLD &
    PIDS+=($!)
done
for FOLD in 0 1 2 3 4; do
    run_fold TCGA-Lung $FOLD &
    PIDS+=($!)
done

echo "PIDs: ${PIDS[*]}"
echo "[$(date '+%H:%M:%S')] Waiting for all folds..."
wait "${PIDS[@]}"
echo "[$(date '+%H:%M:%S')] ALL DONE"
