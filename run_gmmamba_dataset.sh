#!/bin/bash
# Standardized GMMamba runner for all datasets
# Usage: bash /workspace/run_gmmamba_dataset.sh <DATASET> <FOLD> <EPOCHS>

DATASET=$1
FOLD=$2
EPOCHS=$3

if [[ -z "$DATASET" || -z "$FOLD" || -z "$EPOCHS" ]]; then
    echo "Usage: bash run_gmmamba_dataset.sh <DATASET> <FOLD> <EPOCHS>"
    exit 1
fi

WORKSPACE="/workspace"
SPLIT_CSV="${WORKSPACE}/splits/${DATASET}/fold_${FOLD}.csv"
OUTPUT_DIR="${WORKSPACE}/results/GMMamba-native/${DATASET}/fold_${FOLD}"
LOG_FILE="${WORKSPACE}/full_benchmark_logs/GMMamba_native_${DATASET}_fold${FOLD}.log"

# Dataset feature registry
if [[ "$DATASET" == "TCGA-ESCA" ]]; then
    FEATURE_DIR="/data/TCGA_FEATURES/TCGA-ESCA/TCGA-ESCA/features"
elif [[ "$DATASET" == "TCGA-BRCA" ]]; then
    FEATURE_DIR="/data/TCGA_FEATURES/TCGA-BRCA/TCGA-BRCA_IDC/features"
elif [[ "$DATASET" == "TCGA-Lung" ]]; then
    # For Lung, the runner needs to handle multiple dirs if the split CSV has full paths, 
    # but our run_esca.py expects one FEATURE_DIR and joins slide_id + .h5.
    # So for Lung, we need a workaround or the split CSV must contain full paths.
    # However, our prepare_generic_splits.py saves the full path in the 'path' column!
    # I should update run_esca.py to use the 'path' column if it exists.
    FEATURE_DIR="/data/TCGA_FEATURES/TCGA-LUAD/TCGA-LUAD/features" # Placeholder, will be ignored if using 'path'
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

if [[ ! -f "$SPLIT_CSV" ]]; then
    echo "Split CSV not found: $SPLIT_CSV"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
mkdir -p "${WORKSPACE}/full_benchmark_logs"

echo "==================================================" | tee "$LOG_FILE"
echo "Dataset:     $DATASET" | tee -a "$LOG_FILE"
echo "Fold:        $FOLD" | tee -a "$LOG_FILE"
echo "Epochs:      $EPOCHS" | tee -a "$LOG_FILE"
echo "Output:      $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "==================================================" | tee -a "$LOG_FILE"

# Enforce Native Mamba
unset MAMBA_BACKEND
export PYTHONPATH="${WORKSPACE}/GMMamba/GMMamba:${PYTHONPATH}"

# Check native mamba imports
python -c "from mamba_ssm import Mamba; print('mamba_ssm OK')" || { echo "Native Mamba check failed!"; exit 1; }

cd "${WORKSPACE}/GMMamba/GMMamba"
python run_esca.py \
    --fold "$FOLD" \
    --dataset "$DATASET" \
    --split_csv "$SPLIT_CSV" \
    --feature_dir "$FEATURE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --epoch "$EPOCHS" \
    --seed 42 \
    2>&1 | tee -a "$LOG_FILE"

# Run common evaluator
python /workspace/common_evaluator.py \
    --pred_csv "$OUTPUT_DIR/predictions.csv" \
    --output_json "$OUTPUT_DIR/metrics.json" \
    2>&1 | tee -a "$LOG_FILE"
