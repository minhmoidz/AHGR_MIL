#!/bin/bash

# Setup PYTHONPATH
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"

PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
SPLIT="/home/minhtt/Gmmamba_ours/splits/TCGA-Lung/fold_0.csv"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features"
OUT="/home/minhtt/Gmmamba_ours/results/p1_baselines/TCGA-Lung"
COMMON="--fold 0 --split_csv $SPLIT --feature_dir $FEAT --n_classes 2 --epoch 100 --seed 42 --aux_warmup_epochs 5"

mkdir -p "$OUT/baseline" "$OUT/ahgr" "$OUT/ier" "$OUT/hier"

echo "=== Starting Phase 1 Fold 0 Experiments ===" | tee -a "$OUT/summary.txt"
date | tee -a "$OUT/summary.txt"

# Run 1 - Baseline
echo "----------------------------------------" | tee -a "$OUT/summary.txt"
echo "Starting Run 1: Baseline (no IER, no AHGR)..." | tee -a "$OUT/summary.txt"
date | tee -a "$OUT/summary.txt"
if $PYTHON run_ours.py $COMMON --output_dir "$OUT/baseline" 2>&1 | tee "$OUT/baseline/train_log.txt"; then
    echo "Run 1: Baseline COMPLETED SUCCESSFULLY." | tee -a "$OUT/summary.txt"
else
    echo "Run 1: Baseline FAILED." | tee -a "$OUT/summary.txt"
fi
date | tee -a "$OUT/summary.txt"

# Run 2 - +AHGR
echo "----------------------------------------" | tee -a "$OUT/summary.txt"
echo "Starting Run 2: +AHGR only..." | tee -a "$OUT/summary.txt"
date | tee -a "$OUT/summary.txt"
if $PYTHON run_ours.py $COMMON --use_ahgr \
    --group_aux_gamma 0.01 --group_alpha 0.5 --group_beta 0.3 \
    --output_dir "$OUT/ahgr" 2>&1 | tee "$OUT/ahgr/train_log.txt"; then
    echo "Run 2: +AHGR COMPLETED SUCCESSFULLY." | tee -a "$OUT/summary.txt"
else
    echo "Run 2: +AHGR FAILED." | tee -a "$OUT/summary.txt"
fi
date | tee -a "$OUT/summary.txt"

# Run 3 - +IER
echo "----------------------------------------" | tee -a "$OUT/summary.txt"
echo "Starting Run 3: +IER only..." | tee -a "$OUT/summary.txt"
date | tee -a "$OUT/summary.txt"
if $PYTHON run_ours.py $COMMON --use_ier_patch \
    --patch_aux_gamma 0.01 --patch_alpha 0.5 \
    --output_dir "$OUT/ier" 2>&1 | tee "$OUT/ier/train_log.txt"; then
    echo "Run 3: +IER COMPLETED SUCCESSFULLY." | tee -a "$OUT/summary.txt"
else
    echo "Run 3: +IER FAILED." | tee -a "$OUT/summary.txt"
fi
date | tee -a "$OUT/summary.txt"

# Run 4 - +HIER-MIL
echo "----------------------------------------" | tee -a "$OUT/summary.txt"
echo "Starting Run 4: +HIER-MIL (IER + AHGR)..." | tee -a "$OUT/summary.txt"
date | tee -a "$OUT/summary.txt"
if $PYTHON run_ours.py $COMMON --use_ier_patch --use_ahgr \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 \
    --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 \
    --output_dir "$OUT/hier" 2>&1 | tee "$OUT/hier/train_log.txt"; then
    echo "Run 4: +HIER-MIL COMPLETED SUCCESSFULLY." | tee -a "$OUT/summary.txt"
else
    echo "Run 4: +HIER-MIL FAILED." | tee -a "$OUT/summary.txt"
fi
date | tee -a "$OUT/summary.txt"

echo "=== All Phase 1 Fold 0 Experiments Finished ===" | tee -a "$OUT/summary.txt"
date | tee -a "$OUT/summary.txt"
