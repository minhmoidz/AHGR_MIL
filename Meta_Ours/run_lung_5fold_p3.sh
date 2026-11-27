#!/bin/bash
# Phase 3B: Multi-seed ensemble training with SWA + Label Smoothing
# for HIER-MIL on TCGA-Lung (Binary)
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p6_lung/TCGA-Lung"

SEEDS=(42 123 456)

for seed in "${SEEDS[@]}"; do
    for fold in 0 1 2 3 4; do
        SPLIT="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/fold_${fold}.csv"
        OUT_DIR="$OUT_BASE/hier_p3_seed${seed}_fold${fold}"

        echo "=== Phase 3B HIER-MIL: TCGA-Lung seed=$seed fold=$fold ==="
        mkdir -p "$OUT_DIR"

        $PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py --fold $fold \
            --split_csv $SPLIT \
            --feature_dir $FEAT \
            --n_classes 2 \
            --epoch 100 \
            --seed $seed \
            --use_ier_patch \
            --use_ahgr \
            --aux_warmup_epochs 15 \
            --patch_aux_gamma 0.01 \
            --group_aux_gamma 0.0 \
            --group_tau 2.0 \
            --patch_alpha 0.5 \
            --group_alpha 0.5 \
            --group_beta 0.3 \
            --label_smoothing 0.05 \
            --use_swa --swa_start 75 --swa_lr 1e-5 \
            --output_dir "$OUT_DIR" > "$OUT_DIR/train_log.txt" 2>&1
    done
done

echo "=== Phase 3B HIER-MIL: All seeds/folds completed ==="

# Run ensemble aggregation
echo "=== Running ensemble prediction aggregation for HIER-MIL ==="
$PYTHON /home/minhtt/Gmmamba_ours/Meta_Ours/utils/ensemble_predictions.py \
    --results_base "$OUT_BASE" \
    --prefix "hier_p3" \
    --seeds "42,123,456" \
    --n_folds 5 \
    --n_classes 2
