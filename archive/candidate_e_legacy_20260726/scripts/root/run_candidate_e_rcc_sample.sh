#!/bin/bash
# run_candidate_e_rcc_sample.sh

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG_FILE="results/CandidateE_RCC_Sample/pipeline.log"
mkdir -p results/CandidateE_RCC_Sample

echo "==================================================================" | tee -a "$LOG_FILE"
echo "  STARTING CANDIDATE E ON TCGA-RCC_Sample (SMALL SAMPLE)" | tee -a "$LOG_FILE"
echo "  Time: $(date)" | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"

# Run 5 folds
/opt/anaconda3/envs/gmmamba/bin/python Meta_Ours/train_candidate_e_5folds.py \
    --dataset TCGA-RCC_Sample \
    --epochs 30 \
    --alpha_cal 0.5 \
    --alpha_dis 0.5 \
    --run_name CandidateE_RCC_Sample | tee -a "$LOG_FILE"

echo "==================================================================" | tee -a "$LOG_FILE"
echo "  PIPELINE COMPLETED SUCCESSFULLY" | tee -a "$LOG_FILE"
echo "  Time: $(date)" | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"
