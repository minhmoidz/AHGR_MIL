#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# run_p1_ablations.sh — W8Yi Suite Paper 1: Token Economy
# Sweeps all budgets × strategies × models on Lung and Kidney cohorts (Fold 0).
# Full 5-fold can be triggered by passing FOLDS="0 1 2 3 4".
#
# Usage:
#   bash Meta_Ours/w8yi_suite/p1_token_economy/run_p1_ablations.sh
#   bash Meta_Ours/w8yi_suite/p1_token_economy/run_p1_ablations.sh --folds "0 1" --cohorts "lung"
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
SCRIPT="Meta_Ours/w8yi_suite/p1_token_economy/token_economy_bench.py"
LOG_DIR="Meta_Ours/w8yi_suite/docs/logs"
RESULTS_DIR="results/p1_token_economy"

# ── Defaults ─────────────────────────────────────────────────────────────────
FOLDS="${FOLDS:-0}"
COHORTS="${COHORTS:-lung kidney}"
EPOCHS="${EPOCHS:-40}"
SEED="${SEED:-42}"
NUM_BOOT="${NUM_BOOT:-2000}"

# ── CLI overrides ─────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --folds)    FOLDS="$2";   shift 2;;
        --cohorts)  COHORTS="$2"; shift 2;;
        --epochs)   EPOCHS="$2";  shift 2;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

mkdir -p "$LOG_DIR" "$RESULTS_DIR"

MASTER_LOG="$LOG_DIR/P1_master_run.log"
echo "===== P1 Token Economy Master Run =====" | tee -a "$MASTER_LOG"
date | tee -a "$MASTER_LOG"
echo "Cohorts: $COHORTS  Folds: $FOLDS  Epochs: $EPOCHS" | tee -a "$MASTER_LOG"
echo "" | tee -a "$MASTER_LOG"

for COHORT in $COHORTS; do
    for FOLD in $FOLDS; do
        echo "────────────────────────────────────────────────────────" | tee -a "$MASTER_LOG"
        echo "[P1] Starting: cohort=$COHORT fold=$FOLD  $(date)" | tee -a "$MASTER_LOG"
        echo "────────────────────────────────────────────────────────" | tee -a "$MASTER_LOG"

        RUN_LOG="$LOG_DIR/P1_${COHORT}_fold${FOLD}.log"

        $PYTHON "$SCRIPT" \
            --cohort "$COHORT" \
            --fold   "$FOLD"   \
            --epochs "$EPOCHS" \
            --seed   "$SEED"   \
            --num_boot "$NUM_BOOT" \
            --run_all \
            2>&1 | tee -a "$RUN_LOG" "$MASTER_LOG"

        echo "[P1] Finished: cohort=$COHORT fold=$FOLD  $(date)" | tee -a "$MASTER_LOG"
        echo "" | tee -a "$MASTER_LOG"
    done
done

echo "===== ALL P1 RUNS COMPLETE =====" | tee -a "$MASTER_LOG"
date | tee -a "$MASTER_LOG"
