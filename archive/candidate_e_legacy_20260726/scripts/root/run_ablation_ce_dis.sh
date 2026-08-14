#!/usr/bin/env bash
# ==============================================================================
# Execution Script for Candidate E Ablation Study (CE + Dis)
# 
# Runs 5-Fold Training specifically on TCGA-ESCA with L_cal turned off.
# This serves as our CE + Dis ablation study.
# ==============================================================================

set -e

# CUDA Memory Optimization
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

PYTHON_BIN="/opt/anaconda3/envs/gmmamba/bin/python"
RUN_NAME="Ablation_CEDis"
LOG_FILE="/home/minhtt/Gmmamba_ours/results/${RUN_NAME}/ablation_pipeline.log"

mkdir -p /home/minhtt/Gmmamba_ours/results/${RUN_NAME}

echo "==================================================================" | tee -a "$LOG_FILE"
echo "  STARTING ABLATION (CE + Dis) PIPELINE ($(date))"                    | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== [STEP 1/1] Training CE+Dis Loss on TCGA-ESCA (5 Folds, 30 Epochs) ===" | tee -a "$LOG_FILE"
"$PYTHON_BIN" Meta_Ours/train_candidate_e_5folds.py --dataset TCGA-ESCA --epochs 30 --alpha_cal 0.0 --alpha_dis 0.05 --run_name "$RUN_NAME" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"
echo "  ABLATION PIPELINE COMPLETED SUCCESSFULLY ($(date))"                | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"
