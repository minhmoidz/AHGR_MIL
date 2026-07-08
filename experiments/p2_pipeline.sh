#!/usr/bin/env bash
# =============================================================
# P2 Experiment Pipeline — chạy theo thứ tự P2-1, P2-4, P2-2
# Tự động bỏ qua bước đã có metrics.json (resume-safe)
# Log: experiments/pipeline.log
# =============================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="$ROOT/experiments"
RES="$ROOT/results/p2_experiments"
LOG="$EXP/pipeline.log"

PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
RUN_OURS="$ROOT/Ours-GMMamba/run_ours.py"

FEAT_ESCA="$ROOT/data/TCGA-ESCA/TCGA-ESCA/features"
SPLIT_ESCA="$ROOT/splits/TCGA-ESCA"

# Shared hyperparams (final model config)
COMMON_ARGS="--use_hard_group_reweight --use_cross_group_attn --use_cga_cls \
  --reweight_alpha 0.5 --reweight_beta 0.3 --reweight_temperature 2.0 \
  --reweight_min 0.5 --reweight_max 2.0 \
  --label_smoothing 0.05 --group_entropy_weight 0.01 \
  --n_classes 2 --epoch 100 --num_workers 4 --dataset TCGA-ESCA"

# ─────────────────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

run_fold() {
  # run_fold <out_dir> <fold> <extra_args...>
  local out_dir="$1"; local fold="$2"; shift 2
  local metrics="$out_dir/metrics.json"
  if [ -f "$metrics" ]; then
    log "  SKIP fold $fold (already done): $out_dir"
    return 0
  fi
  mkdir -p "$out_dir"
  log "  RUN  fold $fold → $out_dir"
  $PYTHON "$RUN_OURS" \
    --fold "$fold" \
    --split_csv "$SPLIT_ESCA/fold_${fold}.csv" \
    --feature_dir "$FEAT_ESCA" \
    --output_dir "$out_dir" \
    --seed 42 \
    $COMMON_ARGS "$@" \
    >> "$LOG" 2>&1
  log "  DONE fold $fold  AUC=$(python3 -c "import json; d=json.load(open('$metrics')); print(f\"{d['auc']*100:.2f}%\")" 2>/dev/null || echo '?')"
}

# ─────────────────────────────────────────────────────────────
# ============================================================
log "============================================================"
log "  P2 PIPELINE START"
log "============================================================"
mkdir -p "$RES"

# ============================================================
# P2-1: Norm distribution analysis
# ============================================================
log ""
log ">>> STEP 1/3: P2-1 Norm distribution analysis"
NORM_CSV="$EXP/norm_stats.csv"
if [ -f "$NORM_CSV" ]; then
  log "  SKIP: $NORM_CSV exists"
else
  $PYTHON "$EXP/p2_norm_analysis.py" 2>&1 | tee -a "$LOG"
fi

# ============================================================
# P2-4: Hyperparameter sweep (fold_0 only)
#   - Temperature T: 1.0, 1.5, 2.0*, 3.0, 4.0  (*=default)
#   - Lambda λ:      0.001, 0.005, 0.01*, 0.05, 0.1
# ============================================================
log ""
log ">>> STEP 2/3: P2-4 Hyperparameter sweep (fold_0, ESCA UNI2-h)"

T_VALUES="1.0 1.5 2.0 3.0 4.0"
for T in $T_VALUES; do
  OUT="$RES/sweep_T/T_${T}/fold_0"
  run_fold "$OUT" 0 --reweight_temperature "$T"
done
log "  Temperature sweep done."

LAMBDA_VALUES="0.001 0.005 0.01 0.05 0.1"
for LAM in $LAMBDA_VALUES; do
  OUT="$RES/sweep_lambda/L_${LAM}/fold_0"
  run_fold "$OUT" 0 --group_entropy_weight "$LAM"
done
log "  Lambda sweep done."

# ============================================================
# P2-2: Multi-seed variance (seeds 123 & 456, all 5 folds)
#   Seed 42 already exists at results/Ours-GMMamba/TCGA-ESCA/
# ============================================================
log ""
log ">>> STEP 3/3: P2-2 Multi-seed (seeds 123, 456 × 5 folds)"

EXTRA_SEEDS="123 456"
for SEED in $EXTRA_SEEDS; do
  log "  Seed $SEED ..."
  for FOLD in 0 1 2 3 4; do
    OUT="$RES/multi_seed/seed_${SEED}/fold_${FOLD}"
    # Override seed only — all other args same as final model
    run_fold "$OUT" "$FOLD" --seed "$SEED"
  done
  log "  Seed $SEED complete."
done

# ============================================================
# Aggregate all results
# ============================================================
log ""
log ">>> Aggregating P2 results ..."
$PYTHON "$EXP/p2_aggregate.py" 2>&1 | tee -a "$LOG"

log ""
log "============================================================"
log "  P2 PIPELINE DONE"
log "  Full log: $LOG"
log "============================================================"
