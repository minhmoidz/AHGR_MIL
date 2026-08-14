#!/usr/bin/env bash
# ==============================================================================
# Master Execution Script for Candidate E (Calibration-Constrained Loss)
# 
# Runs 5-Fold Training sequentially on TCGA-ESCA and TCGA-Lung, followed by
# automated out-of-fold evaluation and LaTeX paper table generation.
# ==============================================================================

set -e

# CUDA Memory Optimization
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

PYTHON_BIN="/opt/anaconda3/envs/gmmamba/bin/python"
LOG_FILE="/home/minhtt/Gmmamba_ours/results/CandidateE/candidate_e_pipeline.log"

mkdir -p /home/minhtt/Gmmamba_ours/results/CandidateE

echo "==================================================================" | tee -a "$LOG_FILE"
echo "  STARTING SEQUENTIAL CANDIDATE E PIPELINE ($(date))"              | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"

# Step 1: TCGA-ESCA 5-Fold CV
echo "" | tee -a "$LOG_FILE"
echo "=== [STEP 1/3] Training Candidate E Loss on TCGA-ESCA (5 Folds, 50 Epochs) ===" | tee -a "$LOG_FILE"
"$PYTHON_BIN" Meta_Ours/train_candidate_e_5folds.py --epochs 50 --dataset TCGA-ESCA 2>&1 | tee -a "$LOG_FILE"

# Step 2: TCGA-Lung 5-Fold CV
echo "" | tee -a "$LOG_FILE"
echo "=== [STEP 2/3] Training Candidate E Loss on TCGA-Lung (5 Folds, 50 Epochs) ===" | tee -a "$LOG_FILE"
"$PYTHON_BIN" Meta_Ours/train_candidate_e_5folds.py --epochs 50 --dataset TCGA-Lung 2>&1 | tee -a "$LOG_FILE"

# Step 3: Out-of-fold Evaluation & Paper Table Generation
echo "" | tee -a "$LOG_FILE"
echo "=== [STEP 3/3] Evaluating Out-of-Fold Results & Generating Q1 Paper Tables ===" | tee -a "$LOG_FILE"
"$PYTHON_BIN" Meta_Ours/evaluate_candidate_e_paper_tables.py 2>&1 | tee -a "$LOG_FILE"
"$PYTHON_BIN" reports/analyses/generate_paper_tables.py 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"
echo "  PIPELINE COMPLETED SUCCESSFULLY ($(date))"                         | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"
