#!/bin/bash
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-RCC/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p6_rcc/TCGA-RCC"

# Folds
for fold in 0 1 2 3 4; do
    SPLIT="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits/TCGA-Kidney/fold_${fold}.csv"
    
    echo "=== Training HIER-MIL Phase 2 Optimized - Fold $fold ==="
    mkdir -p "$OUT_BASE/hier_opt_p2_fold${fold}"
    
    # Run with group_aux_gamma=0.0 (disable group auxiliary loss to prevent entropy collapse)
    # and group_tau=2.0 (soften predictions to prevent saturation)
    # the runner now automatically saves checkpoints based on val_auc + val_f1
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold \
        --split_csv $SPLIT \
        --feature_dir $FEAT \
        --n_classes 3 \
        --epoch 100 \
        --seed 42 \
        --use_ier_patch \
        --use_ahgr \
        --aux_warmup_epochs 15 \
        --patch_aux_gamma 0.01 \
        --group_aux_gamma 0.0 \
        --group_tau 2.0 \
        --patch_alpha 0.5 \
        --group_alpha 0.5 \
        --group_beta 0.3 \
        --output_dir "$OUT_BASE/hier_opt_p2_fold${fold}" > "$OUT_BASE/hier_opt_p2_fold${fold}/train_log.txt" 2>&1
done

echo "=== All Phase 2 Optimized RCC Benchmarks completed successfully ==="
