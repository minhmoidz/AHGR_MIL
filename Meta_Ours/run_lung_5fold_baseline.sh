#!/bin/bash
# Phase 3B: Baseline (GMMamba) on TCGA-Lung (Binary)
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p6_lung/TCGA-Lung"

seed=42

for fold in 0 1 2 3 4; do
    SPLIT="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/fold_${fold}.csv"
    OUT_DIR="$OUT_BASE/baseline_fold${fold}"

    echo "=== Phase 3B Baseline: TCGA-Lung fold=$fold ==="
    mkdir -p "$OUT_DIR"

    # No IER, no AHGR, no SWA, no label smoothing
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold \
        --split_csv $SPLIT \
        --feature_dir $FEAT \
        --n_classes 2 \
        --epoch 100 \
        --seed $seed \
        --output_dir "$OUT_DIR" > "$OUT_DIR/train_log.txt" 2>&1
done

echo "=== Phase 3B Baseline: All folds completed ==="
