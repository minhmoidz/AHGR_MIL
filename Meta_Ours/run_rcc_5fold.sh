#!/bin/bash
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-RCC/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p6_rcc/TCGA-RCC"

# Folds
for fold in 0 1 2 3 4; do
    SPLIT="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits/TCGA-Kidney/fold_${fold}.csv"
    
    # 1. Baseline
    echo "=== Training Baseline - Fold $fold ==="
    mkdir -p "$OUT_BASE/baseline_fold${fold}"
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold --split_csv $SPLIT --feature_dir $FEAT --n_classes 3 --epoch 100 --seed 42 \
        --output_dir "$OUT_BASE/baseline_fold${fold}" > "$OUT_BASE/baseline_fold${fold}/train_log.txt" 2>&1

    # 2. +IER
    echo "=== Training +IER - Fold $fold ==="
    mkdir -p "$OUT_BASE/ier_fold${fold}"
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold --split_csv $SPLIT --feature_dir $FEAT --n_classes 3 --epoch 100 --seed 42 --use_ier_patch \
        --aux_warmup_epochs 0 --patch_aux_gamma 0.01 --patch_alpha 0.5 \
        --output_dir "$OUT_BASE/ier_fold${fold}" > "$OUT_BASE/ier_fold${fold}/train_log.txt" 2>&1

    # 3. HIER-MIL
    echo "=== Training HIER-MIL - Fold $fold ==="
    mkdir -p "$OUT_BASE/hier_fold${fold}"
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold --split_csv $SPLIT --feature_dir $FEAT --n_classes 3 --epoch 100 --seed 42 --use_ier_patch --use_ahgr \
        --aux_warmup_epochs 0 --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 \
        --output_dir "$OUT_BASE/hier_fold${fold}" > "$OUT_BASE/hier_fold${fold}/train_log.txt" 2>&1
done

echo "=== All RCC 3-class benchmarks completed successfully ==="
