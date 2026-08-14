#!/bin/bash
# Lệnh chạy ablation label_smoothing = 0 cho baseline và ier trên TCGA-ESCA (fold 0-4)
# Ước tính thời gian: Khoảng 1 giờ mỗi fold, 2 phương pháp x 5 fold = 10 lần chạy
# Tổng cộng: ~10 GPU-hours

# BASELINE (MambaMIL) với label_smoothing=0
for FOLD in {0..4}
do
  python Meta_Ours/run_ours.py \
    --dataset TCGA-ESCA \
    --method baseline \
    --fold $FOLD \
    --feature_dir /home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features \
    --split_csv splits/TCGA-ESCA/fold_${FOLD}.csv \
    --output_dir results/ablation_ls0/TCGA-ESCA/baseline_fold${FOLD} \
    --label_smoothing 0.0 \
    --epoch 100 \
    --lr 2e-4
done

# IER với label_smoothing=0
for FOLD in {0..4}
do
  python Meta_Ours/run_ours.py \
    --dataset TCGA-ESCA \
    --method ier \
    --fold $FOLD \
    --feature_dir /home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features \
    --split_csv splits/TCGA-ESCA/fold_${FOLD}.csv \
    --output_dir results/ablation_ls0/TCGA-ESCA/ier_fold${FOLD} \
    --use_ier_patch \
    --patch_alpha 0.5 \
    --patch_aux_gamma 0.01 \
    --label_smoothing 0.0 \
    --epoch 100 \
    --lr 2e-4
done
