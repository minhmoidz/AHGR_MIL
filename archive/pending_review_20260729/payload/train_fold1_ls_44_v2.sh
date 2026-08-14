#!/usr/bin/env bash
export PYTHONPATH="/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
DATASET="TCGA-ESCA"
FOLD=1
SEED=44
EPOCHS=50
STAGE="full_confirmatory"
PROTOCOL_ID="CAL-E-001"
FEATURE_DIR="/home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features"
SPLITS_DIR="/home/minhtt/Gmmamba_ours/splits/TCGA-ESCA"
BASE_OUTPUT="/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold"
BASELINE="/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold1/CE/proxy_metrics.json"
FEATURE_DIR="/home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features"
SPLITS_DIR="/home/minhtt/Gmmamba_ours/splits/TCGA-ESCA"

PROVENANCE_JSON=$(python /home/minhtt/Gmmamba_ours/scripts/prepare_provenance.py \
    --dataset "${DATASET}" --feature-dir "${FEATURE_DIR}" --splits-dir "${SPLITS_DIR}" \
    --manifest-dir "${FEATURE_DIR}" --redacted-dir "${SPLITS_DIR}" 2>/dev/null)

FEATURE_MANIFEST=$(echo "${PROVENANCE_JSON}" | python3 -c "import json,sys; print(json.load(sys.stdin)['manifest_path'])")
SOURCE_SHA256=$(echo "${PROVENANCE_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['folds'][f'fold_${FOLD}']['original_sha256'])")
REDACTED_CSV=$(echo "${PROVENANCE_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['folds'][f'fold_${FOLD}']['redacted_path'])")
FEATURE_MANIFEST=$(echo "${PROVENANCE_JSON}" | python3 -c "import json,sys; print(json.load(sys.stdin)['manifest_path'])")

mkdir -p "/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold1/LS_seed44_v2"

cd /home/minhtt/Gmmamba_ours
export PYTHONPATH="/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
python Meta_Ours/train_candidate_e_fold.py \
    --run-id "confirm-esca-fold1-ls-seed44" \
    --protocol-id "CAL-E-001" \
    --dataset "${DATASET}" \
    --fold 1 \
    --variant LS \
    --seed 44 \
    --stage "full_confirmatory" \
    --split-csv "$(echo "${PROVENANCE_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['folds'][f'fold_1']['redacted_path'])")" \
    --source-split-sha256 "$(echo "${PROVENANCE_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['folds'][f'fold_1']['original_sha256'])")" \
    --feature-dir "${FEATURE_DIR}" \
    --feature-manifest "${FEATURE_MANIFEST}" \
    --output-dir "/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold1/LS_seed44_v2" \
    --baseline-metrics "${BASELINE}" \
    --epochs 50 \
    --learning-rate 5e-5 \
    --n-classes 2 \
    --num-subbags 10 \
    --num-workers 4 \
    --device cuda 2>&1 | tee -a "/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold1/LS_seed44_v2/train_main.log"
