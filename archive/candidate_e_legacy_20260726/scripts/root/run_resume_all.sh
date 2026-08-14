#!/usr/bin/env bash
set -e
echo "Starting TCGA-RCC_Sample resume..."
./run_candidate_e_rcc_sample.sh
echo "Starting TCGA-Lung resume..."
./run_candidate_e_lung_only.sh
echo "All resumed tasks finished!"
