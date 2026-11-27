#!/bin/bash
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p5_esca/TCGA-ESCA"

# 1. Train HIER-MIL Baseline (No IER, No AHGR) - Folds 0-4
for fold in 0 1 2 3 4; do
    echo "=== Training HIER-MIL Baseline on TCGA-ESCA - Fold $fold ==="
    SPLIT="/home/minhtt/Gmmamba_ours/splits/TCGA-ESCA/fold_${fold}.csv"
    mkdir -p "$OUT_BASE/baseline_fold${fold}"
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold --split_csv $SPLIT --feature_dir $FEAT --n_classes 2 --epoch 100 --seed 42 \
        --output_dir "$OUT_BASE/baseline_fold${fold}" > "$OUT_BASE/baseline_fold${fold}/train_log.txt" 2>&1
done

# 2. Train HIER-MIL +IER (Patch-level only) - Folds 0-4
for fold in 0 1 2 3 4; do
    echo "=== Training HIER-MIL +IER on TCGA-ESCA - Fold $fold ==="
    SPLIT="/home/minhtt/Gmmamba_ours/splits/TCGA-ESCA/fold_${fold}.csv"
    mkdir -p "$OUT_BASE/ier_fold${fold}"
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold --split_csv $SPLIT --feature_dir $FEAT --n_classes 2 --epoch 100 --seed 42 --use_ier_patch \
        --aux_warmup_epochs 0 --patch_aux_gamma 0.01 --patch_alpha 0.5 \
        --output_dir "$OUT_BASE/ier_fold${fold}" > "$OUT_BASE/ier_fold${fold}/train_log.txt" 2>&1
done

echo "=== All HIER-MIL ESCA Baselines completed successfully ==="
