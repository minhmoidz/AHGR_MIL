#!/bin/bash
set -eo pipefail
# run_ours_gmmamba_dataset.sh
# Usage: bash run_ours_gmmamba_dataset.sh <DATASET> <FOLD> <EPOCH> <CONFIG_NAME>

DATASET=$1
FOLD=$2
EPOCH=$3
CONFIG_NAME=$4

if [ -z "$DATASET" ] || [ -z "$FOLD" ] || [ -z "$EPOCH" ] || [ -z "$CONFIG_NAME" ]; then
    echo "Usage: bash run_ours_gmmamba_dataset.sh <DATASET> <FOLD> <EPOCH> <CONFIG_NAME>"
    exit 1
fi

BASE_DIR=/home/minhtt/Gmmamba_ours
SPLIT_CSV="${BASE_DIR}/splits/${DATASET}/fold_${FOLD}.csv"
OUTPUT_DIR="${BASE_DIR}/results/Ours-GMMamba/${DATASET}/fold_${FOLD}/${CONFIG_NAME}"
CONFIG_FILE="${BASE_DIR}/Ours-GMMamba/configs/${CONFIG_NAME}.yaml"

# Intelligent dataset routing
if [ "$DATASET" = "TCGA-Lung" ]; then
    FEATURE_DIR="${BASE_DIR}/data/TCGA-Lung/all_features"
elif [ "$DATASET" = "TCGA-ESCA-ResNet18" ]; then
    FEATURE_DIR="${BASE_DIR}/data/TCGA-ESCA-ResNet18/h5_files"
else
    FEATURE_DIR="${BASE_DIR}/data/${DATASET}/${DATASET}/features"
fi

echo "[Ours-GMMamba] Running ${DATASET} Fold ${FOLD} with ${CONFIG_NAME} for ${EPOCH} epochs..."
echo "[Ours-GMMamba] Feature directory: ${FEATURE_DIR}"
echo "[Ours-GMMamba] Split CSV: ${SPLIT_CSV}"
echo "[Ours-GMMamba] Output directory: ${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}"

# Dynamically unpack YAML config into CLI arguments
EXTRA_ARGS=$(python3 -c "
import yaml
valid=['epoch', 'seed', 'num_subbags', 'mask_ratio', 'num_workers', 'use_hard_group_reweight', 'reweight_alpha', 'reweight_beta', 'reweight_min', 'reweight_max', 'reweight_temperature', 'group_entropy_weight', 'residual_gamma', 'label_smoothing', 'entropy_reg_weight', 'use_contrastive_reweight', 'use_cross_group_attn', 'use_cga_cls']
d=yaml.safe_load(open('$CONFIG_FILE'))
print(' '.join([f'--{k} {v}' for k, v in d.items() if k in valid and v is not None and not isinstance(v, bool)] + [f'--{k}' for k, v in d.items() if k in valid and isinstance(v, bool) and v]))
")

python ${BASE_DIR}/Ours-GMMamba/run_ours.py \
    --split_csv "$SPLIT_CSV" \
    --feature_dir "$FEATURE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --fold "$FOLD" \
    --dataset "$DATASET" \
    --n_classes 2 \
    $EXTRA_ARGS \
    2>&1 | tee "${OUTPUT_DIR}/runner.log"
