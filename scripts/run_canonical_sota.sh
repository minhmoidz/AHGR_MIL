#!/usr/bin/env bash
# DEPRECATED: this launcher runs ACMIL/DSMIL/TransMIL DIRECTLY without the
# provenance wrapper and reuses the canonical matrix output dirs. It must NOT
# be used for the canonical 28-run batch. Use:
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
EPOCHS=100

mkdir -p "$OUT_ROOT" logs

export PYTHONPATH="${PWD}/GMMamba/GMMamba:${PWD}/MambaMIL/MambaMIL:${PYTHONPATH:-}"

for f in 0 1 2 3 4; do
    # ACMIL
    out="$OUT_ROOT/ACMIL_seed${SEED}_fold${f}"
    if [[ ! -f "$out/predictions.csv" ]]; then
        echo ">>> ACMIL fold$f"
        (cd ACMIL/ACMIL && python run_esca.py \
            --fold "$f" \
            --split_csv "../../$SPLIT_DIR/fold_${f}.csv" \
            --feature_dir "../../$FEAT_DIR" \
            --output_dir "../../$out" \
            --epoch "$EPOCHS" \
            --lr 1e-4 \
            --seed "$SEED" \
            --num_workers 0 2>&1) | tee "logs/ACMIL_f${f}.log"
    else
        echo "SKIP $out"
    fi

    # DSMIL
    out="$OUT_ROOT/DSMIL_seed${SEED}_fold${f}"
    if [[ ! -f "$out/predictions.csv" ]]; then
        echo ">>> DSMIL fold$f"
        (cd dsmil-wsi && python run_esca_uni.py \
            --fold "$f" \
            --split_csv "../$SPLIT_DIR/fold_${f}.csv" \
            --feature_dir "../$FEAT_DIR" \
            --output_dir "../$out" \
            --epoch "$EPOCHS" \
            --lr 2e-4 \
            --seed "$SEED" \
            --num_workers 0 2>&1) | tee "logs/DSMIL_f${f}.log"
    else
        echo "SKIP $out"
    fi

    # TransMIL
    out="$OUT_ROOT/TransMIL_seed${SEED}_fold${f}"
    if [[ ! -f "$out/predictions.csv" ]]; then
        echo ">>> TransMIL fold$f"
        (cd TransMIL/TransMIL && python run_esca.py \
            --fold "$f" \
            --split_csv "../../$SPLIT_DIR/fold_${f}.csv" \
            --feature_dir "../../$FEAT_DIR" \
            --output_dir "../../$out" \
            --epoch "$EPOCHS" \
            --lr 2e-4 \
            --seed "$SEED" \
            --num_workers 0 2>&1) | tee "logs/TransMIL_f${f}.log"
    else
        echo "SKIP $out"
    fi
done
