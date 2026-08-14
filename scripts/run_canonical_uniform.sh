#!/usr/bin/env bash
# DEPRECATED: this launcher calls run_ours.py DIRECTLY (no provenance) using
# the old uniform_ctrl naming. The canonical uniform family is
# uniform_grace_identity_ctrl (via scripts/run_canonical_lung.sh). Use:
#     bash scripts/run_canonical_lung.sh
set -euo pipefail

if [ "${ALLOW_LEGACY:-0}" != "1" ]; then
    echo "[ABORT] $(basename "$0") is deprecated and bypasses the provenance wrapper." >&2
    echo "         Use 'bash scripts/run_canonical_lung.sh' instead. Set ALLOW_LEGACY=1 to force." >&2
    exit 1
fi

SPLIT_DIR="splits/canonical/TCGA-Lung"
FEAT_DIR="data/TCGA-Lung/all_features"
OUT_ROOT="results/canonical/TCGA-Lung"
SEED=42
LS=0.0
EPOCHS=100

mkdir -p "$OUT_ROOT" logs
export PYTHONPATH="${PWD}/GMMamba/GMMamba:${PWD}/MambaMIL/MambaMIL:${PYTHONPATH:-}"

run_ours () {
  local mode="$1"; shift
  for f in 0 1 2 3 4; do
    local out="$OUT_ROOT/${mode}_seed${SEED}_fold${f}"
    [[ -f "$out/predictions.csv" ]] && { echo "SKIP $out"; continue; }
    echo ">>> $mode fold$f"
    python Meta_Ours/run_ours.py \
      --fold "$f" --split_csv "$SPLIT_DIR/fold_${f}.csv" \
      --feature_dir "$FEAT_DIR" --output_dir "$out" \
      --n_classes 2 --epoch "$EPOCHS" --seed "$SEED" \
      --label_smoothing "$LS" "$@" 2>&1 | tee "logs/${mode}_f${f}.log"
  done
}

run_ours uniform_ctrl --use_ier_patch --use_ahgr --group_aux_gamma 0.1 --grace_control uniform

echo ">>> UNIFORM_CTRL finished. Moving to SOTA..."
bash scripts/run_canonical_sota.sh
