#!/bin/bash

# Setup PYTHONPATH
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"

PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p1_baselines/TCGA-Lung"

echo "=== Starting 5-Fold Cross-Validation (Folds 1 to 4) ===" | tee -a "$OUT_BASE/5fold_summary.txt"
date | tee -a "$OUT_BASE/5fold_summary.txt"

for fold in 1 2 3 4; do
    echo "========================================" | tee -a "$OUT_BASE/5fold_summary.txt"
    echo "=== Huấn luyện Fold $fold ===" | tee -a "$OUT_BASE/5fold_summary.txt"
    date | tee -a "$OUT_BASE/5fold_summary.txt"
    
    SPLIT="/home/minhtt/Gmmamba_ours/splits/TCGA-Lung/fold_${fold}.csv"
    COMMON="--fold ${fold} --split_csv $SPLIT --feature_dir $FEAT --n_classes 2 --epoch 100 --seed 42 --aux_warmup_epochs 5"
    
    # 1. Baseline
    echo "Starting Fold $fold: Baseline..." | tee -a "$OUT_BASE/5fold_summary.txt"
    mkdir -p "$OUT_BASE/baseline_fold$fold"
    if $PYTHON run_ours.py $COMMON --output_dir "$OUT_BASE/baseline_fold$fold" 2>&1 | tee "$OUT_BASE/baseline_fold$fold/train_log.txt"; then
        echo "Fold $fold: Baseline COMPLETED SUCCESSFULLY." | tee -a "$OUT_BASE/5fold_summary.txt"
    else
        echo "Fold $fold: Baseline FAILED." | tee -a "$OUT_BASE/5fold_summary.txt"
    fi
    
    # 2. +AHGR
    echo "Starting Fold $fold: +AHGR..." | tee -a "$OUT_BASE/5fold_summary.txt"
    mkdir -p "$OUT_BASE/ahgr_fold$fold"
    if $PYTHON run_ours.py $COMMON --use_ahgr \
        --group_aux_gamma 0.01 --group_alpha 0.5 --group_beta 0.3 \
        --output_dir "$OUT_BASE/ahgr_fold$fold" 2>&1 | tee "$OUT_BASE/ahgr_fold$fold/train_log.txt"; then
        echo "Fold $fold: +AHGR COMPLETED SUCCESSFULLY." | tee -a "$OUT_BASE/5fold_summary.txt"
    else
        echo "Fold $fold: +AHGR FAILED." | tee -a "$OUT_BASE/5fold_summary.txt"
    fi
    
    # 3. +IER
    echo "Starting Fold $fold: +IER..." | tee -a "$OUT_BASE/5fold_summary.txt"
    mkdir -p "$OUT_BASE/ier_fold$fold"
    if $PYTHON run_ours.py $COMMON --use_ier_patch \
        --patch_aux_gamma 0.01 --patch_alpha 0.5 \
        --output_dir "$OUT_BASE/ier_fold$fold" 2>&1 | tee "$OUT_BASE/ier_fold$fold/train_log.txt"; then
        echo "Fold $fold: +IER COMPLETED SUCCESSFULLY." | tee -a "$OUT_BASE/5fold_summary.txt"
    else
        echo "Fold $fold: +IER FAILED." | tee -a "$OUT_BASE/5fold_summary.txt"
    fi
    
    # 4. +HIER
    echo "Starting Fold $fold: +HIER-MIL..." | tee -a "$OUT_BASE/5fold_summary.txt"
    mkdir -p "$OUT_BASE/hier_fold$fold"
    if $PYTHON run_ours.py $COMMON --use_ier_patch --use_ahgr \
        --patch_aux_gamma 0.01 --group_aux_gamma 0.01 \
        --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 \
        --output_dir "$OUT_BASE/hier_fold$fold" 2>&1 | tee "$OUT_BASE/hier_fold$fold/train_log.txt"; then
        echo "Fold $fold: +HIER-MIL COMPLETED SUCCESSFULLY." | tee -a "$OUT_BASE/5fold_summary.txt"
    else
        echo "Fold $fold: +HIER-MIL FAILED." | tee -a "$OUT_BASE/5fold_summary.txt"
    fi
done

echo "=== All 5-Fold Cross-Validation Experiments Finished ===" | tee -a "$OUT_BASE/5fold_summary.txt"
date | tee -a "$OUT_BASE/5fold_summary.txt"
