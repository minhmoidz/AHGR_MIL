#!/usr/bin/env bash
# Run one baseline method on TCGA-Lung for a specific fold with robust logging.
#
# Usage:
#   bash run_one_baseline_lung.sh <METHOD> <FOLD> [EPOCHS]

set -e
set -o pipefail

METHOD=${1:?"Usage: $0 <METHOD> <FOLD> [EPOCHS]"}
FOLD=${2:?"Usage: $0 <METHOD> <FOLD> [EPOCHS]"}
EPOCHS=${3:-100}

WORKSPACE="/home/minhtt/Gmmamba_ours"
DATASET="TCGA-Lung"
FEAT_DIR="${WORKSPACE}/data/TCGA-Lung/all_features"
SPLIT_CSV="${WORKSPACE}/splits/${DATASET}/fold_${FOLD}.csv"
OUTPUT_DIR="${WORKSPACE}/results/${METHOD}/${DATASET}/fold_${FOLD}"
RUNNER_LOG="${OUTPUT_DIR}/runner.log"

# Check split file exists
if [ ! -f "${SPLIT_CSV}" ]; then
    echo "[ERROR] Split file not found: ${SPLIT_CSV}"
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"
echo "==================================================" | tee -a "${RUNNER_LOG}"
echo "Dataset:     ${DATASET}" | tee -a "${RUNNER_LOG}"
echo "Method:      ${METHOD}" | tee -a "${RUNNER_LOG}"
echo "Fold:        ${FOLD}" | tee -a "${RUNNER_LOG}"
echo "Epochs:      ${EPOCHS}" | tee -a "${RUNNER_LOG}"
echo "Feature dir: ${FEAT_DIR}" | tee -a "${RUNNER_LOG}"
echo "Split CSV:   ${SPLIT_CSV}" | tee -a "${RUNNER_LOG}"
echo "Output:      ${OUTPUT_DIR}" | tee -a "${RUNNER_LOG}"
echo "Log file:    ${RUNNER_LOG}" | tee -a "${RUNNER_LOG}"
echo "==================================================" | tee -a "${RUNNER_LOG}"

# Set up the conda environment path and PYTHONPATH to ensure everything runs fine
export PATH="/opt/anaconda3/envs/gmmamba/bin:$PATH"
export PYTHONPATH="${WORKSPACE}/GMMamba/GMMamba:${WORKSPACE}/MambaMIL/MambaMIL:${PYTHONPATH:-}"

case "${METHOD}" in

    ACMIL)
        cd "${WORKSPACE}/ACMIL/ACMIL"
        CMD="python run_esca.py \
            --fold ${FOLD} \
            --split_csv ${SPLIT_CSV} \
            --feature_dir ${FEAT_DIR} \
            --output_dir ${OUTPUT_DIR} \
            --epoch ${EPOCHS} \
            --lr 1e-4 \
            --seed 42 \
            --num_workers 0"
        ;;

    IBMIL)
        cd "${WORKSPACE}/IBMIL/IBMIL"
        CMD="python train_esca.py \
            --fold ${FOLD} \
            --split_csv ${SPLIT_CSV} \
            --feature_dir ${FEAT_DIR} \
            --output_dir ${OUTPUT_DIR} \
            --epoch ${EPOCHS} \
            --lr 1e-4 \
            --seed 42 \
            --num_workers 0"
        ;;

    DSMIL|DSMIL-native)
        cd "${WORKSPACE}/dsmil-wsi"
        CMD="python run_esca_uni.py \
            --fold ${FOLD} \
            --split_csv ${SPLIT_CSV} \
            --feature_dir ${FEAT_DIR} \
            --output_dir ${OUTPUT_DIR} \
            --epoch ${EPOCHS} \
            --lr 2e-4 \
            --seed 42 \
            --num_workers 0"
        ;;

    *)
        echo "[ERROR] Unknown method: ${METHOD}" | tee -a "${RUNNER_LOG}"
        exit 1
        ;;
esac

echo "[RUNNING] ${CMD}" | tee -a "${RUNNER_LOG}"
eval "${CMD}" 2>&1 | tee -a "${RUNNER_LOG}"

# Check predictions.csv exists before running evaluator
if [ ! -f "${OUTPUT_DIR}/predictions.csv" ]; then
    echo "[FAIL] predictions.csv not found for ${METHOD} fold ${FOLD}!" | tee -a "${RUNNER_LOG}"
    echo "Check train.log: ${OUTPUT_DIR}/train.log" | tee -a "${RUNNER_LOG}"
    exit 1
fi

# Run common evaluator on predictions.csv
echo "" | tee -a "${RUNNER_LOG}"
echo "Running common evaluator..." | tee -a "${RUNNER_LOG}"
python "${WORKSPACE}/common_evaluator.py" \
    --pred_csv "${OUTPUT_DIR}/predictions.csv" \
    --output_json "${OUTPUT_DIR}/metrics.json" \
    --split test 2>&1 | tee -a "${RUNNER_LOG}"

echo "" | tee -a "${RUNNER_LOG}"
echo "[DONE] ${METHOD} fold=${FOLD} execution completed successfully." | tee -a "${RUNNER_LOG}"
echo "Metrics output (${OUTPUT_DIR}/metrics.json):" | tee -a "${RUNNER_LOG}"
cat "${OUTPUT_DIR}/metrics.json" | tee -a "${RUNNER_LOG}"
echo "" | tee -a "${RUNNER_LOG}"
