#!/bin/bash
# Wait for GMMamba fold 4 to complete, kill main retrain, then run only Ours folds.

LOGDIR=/home/minhtt/Gmmamba_ours/results/retrain_156_logs
BASE=/home/minhtt/Gmmamba_ours
EPOCH=100
OURS_CONFIG="v_temp2_cga_ls_cls"
RETRAIN_PID=4119885

echo "[$(date '+%H:%M:%S')] Monitoring — waiting for GMMamba fold 4 to complete..."
until grep -q "DONE" "${LOGDIR}/GMMamba_fold4.log" 2>/dev/null; do
    sleep 30
done
echo "[$(date '+%H:%M:%S')] GMMamba fold 4 done. Killing main retrain (PID ${RETRAIN_PID})..."
kill "${RETRAIN_PID}" 2>/dev/null || true
sleep 3

echo "[$(date '+%H:%M:%S')] Starting Ours-GMMamba folds (5 folds sequential)..."
for FOLD in 0 1 2 3 4; do
    LOG="${LOGDIR}/Ours_fold${FOLD}.log"
    echo "[$(date '+%H:%M:%S')] START Ours fold ${FOLD}" | tee "$LOG"
    conda run -n gmmamba bash "${BASE}/run_ours_gmmamba_dataset.sh" \
        TCGA-ESCA "$FOLD" "$EPOCH" "$OURS_CONFIG" 2>&1 | tee -a "$LOG"
    echo "[$(date '+%H:%M:%S')] DONE  Ours fold ${FOLD}" | tee -a "$LOG"
done

echo "[$(date '+%H:%M:%S')] ALL DONE — GMMamba 5 folds + Ours 5 folds complete."
