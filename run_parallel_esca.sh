#!/bin/bash
# Chạy song song: GMMamba folds 3+4 (fold 2 đang chạy từ trước),
# sau đó Ours folds 0-4 song song (max 4 cùng lúc để an toàn VRAM).

set -eo pipefail
BASE=/home/minhtt/Gmmamba_ours
LOGDIR="${BASE}/results/retrain_156_logs"
EPOCH=100
OURS_CONFIG="v_temp2_cga_ls_cls"

run_gmmamba_fold() {
    local FOLD=$1
    local LOG="${LOGDIR}/GMMamba_fold${FOLD}.log"
    echo "[$(date '+%H:%M:%S')] START GMMamba fold ${FOLD}" | tee "$LOG"
    bash "${BASE}/run_one_baseline_esca.sh" GMMamba "$FOLD" "$EPOCH" 2>&1 | tee -a "$LOG"
    echo "[$(date '+%H:%M:%S')] DONE  GMMamba fold ${FOLD}" | tee -a "$LOG"
}

run_ours_fold() {
    local FOLD=$1
    local LOG="${LOGDIR}/Ours_fold${FOLD}.log"
    echo "[$(date '+%H:%M:%S')] START Ours fold ${FOLD}" | tee "$LOG"
    conda run -n gmmamba bash "${BASE}/run_ours_gmmamba_dataset.sh" \
        TCGA-ESCA "$FOLD" "$EPOCH" "$OURS_CONFIG" 2>&1 | tee -a "$LOG"
    echo "[$(date '+%H:%M:%S')] DONE  Ours fold ${FOLD}" | tee -a "$LOG"
}

export -f run_gmmamba_fold run_ours_fold
export BASE LOGDIR EPOCH OURS_CONFIG

# ── Phase 1: GMMamba folds 3 và 4 song song (fold 2 đang chạy) ──────────────
echo "[$(date '+%H:%M:%S')] Phase 1: GMMamba fold 3+4 start in parallel..."
run_gmmamba_fold 3 &
P3=$!
run_gmmamba_fold 4 &
P4=$!

# Chờ fold 2 hoàn thành (theo dõi qua log)
echo "[$(date '+%H:%M:%S')] Waiting for GMMamba fold 2 (already running)..."
until grep -q "DONE" "${LOGDIR}/GMMamba_fold2.log" 2>/dev/null; do
    sleep 30
done
echo "[$(date '+%H:%M:%S')] GMMamba fold 2 complete."

# Chờ fold 3+4
wait $P3 $P4
echo "[$(date '+%H:%M:%S')] Phase 1 DONE: GMMamba folds 2+3+4 all complete."

# Kill retrain script (đã paused, không cần nữa)
kill -KILL 4119885 2>/dev/null || true

# ── Phase 2: Ours folds 0-4 song song (max 4 để an toàn VRAM 24GB) ──────────
echo "[$(date '+%H:%M:%S')] Phase 2: Ours folds 0-3 in parallel..."
run_ours_fold 0 &
run_ours_fold 1 &
run_ours_fold 2 &
run_ours_fold 3 &
wait
echo "[$(date '+%H:%M:%S')] Ours folds 0-3 done. Starting fold 4..."
run_ours_fold 4
echo "[$(date '+%H:%M:%S')] ALL DONE — GMMamba 5 folds + Ours 5 folds complete."
