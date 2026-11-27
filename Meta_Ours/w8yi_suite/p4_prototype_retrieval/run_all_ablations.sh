#!/bin/bash
set -e

# Make sure we use the correct environment
PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
SCRIPT_PATH="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/p4_prototype_retrieval/retrieval_bench.py"

echo "=== Starting W8Yi Suite Paper 4 (Prototype Retrieval) Ablations ==="
date

# 1. Kidney Cohort Ablations
for K in 5 10 20 50; do
    echo "--------------------------------------------------"
    echo "Running Kidney cohort with K=$K"
    echo "--------------------------------------------------"
    $PYTHON $SCRIPT_PATH --cohort kidney --k $K
done

# 2. Lung Cohort Ablations
for K in 5 10 20 50; do
    echo "--------------------------------------------------"
    echo "Running Lung cohort with K=$K"
    echo "--------------------------------------------------"
    $PYTHON $SCRIPT_PATH --cohort lung --k $K
done

echo "=== All Ablations Completed! ==="
date
