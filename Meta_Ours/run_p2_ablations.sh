#!/bin/bash

# Setup PYTHONPATH
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"

PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p2_ablations/TCGA-Lung"
SPLIT="/home/minhtt/Gmmamba_ours/splits/TCGA-Lung/fold_0.csv"

# Base common command for +HIER-MIL
BASE_HIER="run_ours.py --fold 0 --split_csv $SPLIT --feature_dir $FEAT --n_classes 2 --epoch 100 --seed 42 --use_ier_patch --use_ahgr"

mkdir -p "$OUT_BASE"
echo "=== Starting Phase 2 Ablation Studies ===" | tee -a "$OUT_BASE/ablation_summary.txt"
echo "| Ablation Model | AUROC | AUPRC | Macro-F1 | ECE | Brier |" | tee -a "$OUT_BASE/ablation_summary.txt"
echo "|---|---|---|---|---|---|" | tee -a "$OUT_BASE/ablation_summary.txt"

# 1. Abl-1: Parabolic Entropy routing
echo "Running Abl-1: Parabolic Entropy routing..."
mkdir -p "$OUT_BASE/abl1_parabola"
if $PYTHON $BASE_HIER --patch_entropy_mode parabola --group_entropy_mode parabola \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl1_parabola" > "$OUT_BASE/abl1_parabola/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl1_parabola/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl1_parabola | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

# 2. Abl-2: No Warmup Epochs
echo "Running Abl-2: No Warmup Epochs..."
mkdir -p "$OUT_BASE/abl2_nowarmup"
if $PYTHON $BASE_HIER --aux_warmup_epochs 0 \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 \
    --output_dir "$OUT_BASE/abl2_nowarmup" > "$OUT_BASE/abl2_nowarmup/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl2_nowarmup/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl2_nowarmup | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

# 3a. Abl-3a: Low Aux Weight (gamma = 0.001)
echo "Running Abl-3a: Low Aux Weight (gamma=0.001)..."
mkdir -p "$OUT_BASE/abl3a_lowgamma"
if $PYTHON $BASE_HIER --patch_aux_gamma 0.001 --group_aux_gamma 0.001 \
    --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl3a_lowgamma" > "$OUT_BASE/abl3a_lowgamma/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl3a_lowgamma/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl3a_lowgamma | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

# 3b. Abl-3b: High Aux Weight (gamma = 0.05)
echo "Running Abl-3b: High Aux Weight (gamma=0.05)..."
mkdir -p "$OUT_BASE/abl3b_highgamma"
if $PYTHON $BASE_HIER --patch_aux_gamma 0.05 --group_aux_gamma 0.05 \
    --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl3b_highgamma" > "$OUT_BASE/abl3b_highgamma/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl3b_highgamma/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl3b_highgamma | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

# 4. Abl-4: Wider Clamp Bounds ([0.2, 3.0])
echo "Running Abl-4: Wider Clamp Bounds ([0.2, 3.0])..."
mkdir -p "$OUT_BASE/abl4_wideclamp"
if $PYTHON $BASE_HIER --patch_w_min 0.2 --patch_w_max 3.0 --group_w_min 0.2 --group_w_max 3.0 \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl4_wideclamp" > "$OUT_BASE/abl4_wideclamp/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl4_wideclamp/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl4_wideclamp | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

# 5. Abl-5: Higher Softmax Temperature (tau = 4.0)
echo "Running Abl-5: Higher Softmax Temperature (tau=4.0)..."
mkdir -p "$OUT_BASE/abl5_hightau"
if $PYTHON $BASE_HIER --patch_tau 4.0 --group_tau 4.0 \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl5_hightau" > "$OUT_BASE/abl5_hightau/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl5_hightau/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl5_hightau | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

# 6. Abl-6: Random Routing weights
echo "Running Abl-6: Random Routing weights..."
mkdir -p "$OUT_BASE/abl6_randomrouting"
if $PYTHON $BASE_HIER --use_random_routing \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl6_randomrouting" > "$OUT_BASE/abl6_randomrouting/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl6_randomrouting/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl6_randomrouting | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

# 7. Abl-7: Attention-Only (alpha=0.0)
echo "Running Abl-7: Attention-Only (alpha=0.0)..."
mkdir -p "$OUT_BASE/abl7_attentiononly"
if $PYTHON $BASE_HIER --patch_alpha 0.0 --group_alpha 0.0 \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl7_attentiononly" > "$OUT_BASE/abl7_attentiononly/train_log.txt" 2>&1; then
    $PYTHON utils/eval_ablation.py "$OUT_BASE/abl7_attentiononly/predictions.csv" | tee -a "$OUT_BASE/ablation_summary.txt"
else
    echo "| abl7_attentiononly | FAILED | FAILED | FAILED | FAILED | FAILED |" | tee -a "$OUT_BASE/ablation_summary.txt"
fi

echo "=== Phase 2 Ablation Studies Finished ===" | tee -a "$OUT_BASE/ablation_summary.txt"
date | tee -a "$OUT_BASE/ablation_summary.txt"
