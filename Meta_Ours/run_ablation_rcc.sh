#!/bin/bash
# Phase 3C: Ablation studies on TCGA-RCC
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-RCC/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p6_rcc_ablation/TCGA-RCC"

# We run ablations with 3 seeds to ensure statistical significance
SEEDS=(42 123 456)

configs=(
    "baseline_p3|"
    "ier_p3|--use_ier_patch --patch_alpha 0.5 --patch_aux_gamma 0.01"
    "ahgr_p3|--use_ahgr --group_alpha 0.5 --group_beta 0.3 --group_aux_gamma 0.0 --group_tau 2.0"
    "hier_p3|--use_ier_patch --use_ahgr --patch_alpha 0.5 --patch_aux_gamma 0.01 --group_alpha 0.5 --group_beta 0.3 --group_aux_gamma 0.0 --group_tau 2.0"
    "hier_ls_p3|--use_ier_patch --use_ahgr --patch_alpha 0.5 --patch_aux_gamma 0.01 --group_alpha 0.5 --group_beta 0.3 --group_aux_gamma 0.0 --group_tau 2.0 --label_smoothing 0.05"
)

for config in "${configs[@]}"; do
    IFS="|" read name flags <<< "$config"
    for seed in "${SEEDS[@]}"; do
        for fold in 0 1 2 3 4; do
            SPLIT="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits/TCGA-Kidney/fold_${fold}.csv"
            OUT_DIR="$OUT_BASE/${name}_seed${seed}_fold${fold}"

            echo "=== Phase 3C Ablation: $name seed=$seed fold=$fold ==="
            mkdir -p "$OUT_DIR"

            # Execute python with expanded flags
            $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold \
                --split_csv $SPLIT \
                --feature_dir $FEAT \
                --n_classes 3 \
                --epoch 100 \
                --seed $seed \
                --aux_warmup_epochs 15 \
                $flags \
                --output_dir "$OUT_DIR" > "$OUT_DIR/train_log.txt" 2>&1
        done
    done
    
    # Run ensemble aggregation for this ablation config
    $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/utils/ensemble_predictions.py \
        --results_base "$OUT_BASE" \
        --prefix "$name" \
        --seeds "42,123,456" \
        --n_folds 5 \
        --n_classes 3
done

echo "=== Phase 3C Ablations completed ==="
