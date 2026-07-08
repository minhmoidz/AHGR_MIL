#!/bin/bash
# Run Lung 5-fold in parallel for cga_cls_only ablation.
# Launch this after ESCA finishes.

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

echo "[$(date '+%H:%M:%S')] Launching Lung 5 folds in parallel..."
PIDS=()
for FOLD in 0 1 2 3 4; do
    run_fold TCGA-Lung $FOLD &
    PIDS+=($!)
done

echo "Lung PIDs: ${PIDS[*]}"
wait "${PIDS[@]}"
echo "[$(date '+%H:%M:%S')] Lung ALL DONE"
