#!/usr/bin/env bash
# =============================================================================
# run_fair_all.sh — MASTER runner cho protocol CHUẨN HOÁ đồng bộ (canonical).
#
# MỘT protocol cho MỌI method (OURS + 6 baselines) để so sánh công bằng:
#   - Split        : splits/canonical/<DATASET>/fold_{0..4}.csv (patient-stratified)
#   - Features     : data/<DATASET>/all_features/*.h5  (UNI2-h, 1536-D)
#   - Epochs       : 100 (mặc định, khớp mọi method)
#   - Seed         : 42
#   - num_workers  : 0
#   - label_smooth : 0.0
#   - Model select : joint val_auc + val_f1, gate epoch >= 15 (ĐỒNG BỘ mọi method)
#   - Metric chính : patient-level (common_evaluator, map qua split_csv)
#
# OUTPUT LAYOUT (chuẩn):
#   results/fair/<DATASET>/<METHOD>/fold_<FOLD>/
#       predictions.csv   (schema chuẩn: slide_id,patient_id,label,prob,pred,fold,split)
#       metrics.json      (slide_* + patient_*)
#       train.log / runner.log / provenance.yaml / config.yaml
#
# Usage:
#   bash scripts/run_fair_all.sh <DATASET> <METHODS...>   # e.g. TCGA-Lung ACMIL MambaMIL OURS
#   DATASET=TCGA-Lung FOLDS="0 1 2 3 4" EPOCHS=100 bash scripts/run_fair_all.sh TCGA-Lung ALL
# =============================================================================
set -e
set -o pipefail

CONDA_ENV="gmmamba"
WORKSPACE="/home/minhtt/Gmmamba_ours"

DATASET=${1:?Usage: $0 <DATASET> <METHODS...>}
METHODS="${@:2}"
[ -n "${METHODS}" ] || METHODS="ALL"

FOLDS=${FOLDS:-"0 1 2 3 4"}
EPOCHS=${EPOCHS:-100}
SEED=${SEED:-42}
SPLIT_DIR="${WORKSPACE}/splits/canonical/${DATASET}"
FEAT_DIR="${WORKSPACE}/data/${DATASET}/all_features"
ROOT_OUT="${WORKSPACE}/results/fair/${DATASET}"

if [ ! -d "${SPLIT_DIR}" ]; then
    echo "[ERROR] canonical split dir not found: ${SPLIT_DIR}"
    exit 1
fi
if [ ! -d "${FEAT_DIR}" ]; then
    echo "[ERROR] feature dir not found: ${FEAT_DIR}"
    exit 1
fi

ALL_METHODS="ACMIL GMMamba IBMIL MambaMIL TransMIL DSMIL OURS"
if [ "${METHODS}" = "ALL" ]; then
    METHODS="${ALL_METHODS}"
fi

mkdir -p "${ROOT_OUT}"
export PATH="/opt/anaconda3/envs/gmmamba/bin:$PATH"
export PYTHONPATH="${WORKSPACE}/GMMamba/GMMamba:${WORKSPACE}/MambaMIL/MambaMIL:${PYTHONPATH:-}"
export MAMBA_BACKEND="native"

log_run() { echo "[$(date '+%F %T')] $*"; }

run_one() {
    local method=$1 fold=$2
    local split_csv="${SPLIT_DIR}/fold_${fold}.csv"
    local outdir="${ROOT_OUT}/${method}/fold_${fold}"
    local runner="${outdir}/runner.log"
    mkdir -p "${outdir}"
    echo "==================================================" >>"${runner}"
    echo "Dataset: ${DATASET} (CANONICAL, FAIR protocol)" >>"${runner}"
    echo "Method:  ${method} | fold ${fold} | epoch ${EPOCHS} | seed ${SEED}" >>"${runner}"
    echo "Selection: joint val_auc+val_f1 gate>=15 | metric: patient-level" >>"${runner}"
    echo "Split:   ${split_csv}" >>"${runner}"
    echo "Features:${FEAT_DIR}" >>"${runner}"
    echo "Output:  ${outdir}" >>"${runner}"
    echo "==================================================" >>"${runner}"

    if [ -f "${outdir}/metrics.json" ] && [ -f "${outdir}/predictions.csv" ]; then
        log_run "SKIP ${method} fold${fold} (đã có metrics.json)"
        return 0
    fi

    case "${method}" in
        OURS)
            # baseline: IERPatch + AHGR (routing học). Thêm nhánh theo --grace_* nếu cần.
            local cmd=()
            cd "${WORKSPACE}"
            conda run -n "${CONDA_ENV}" bash -c "
                export PYTHONPATH='${PYTHONPATH}'
                export MAMBA_BACKEND=native
                python Meta_Ours/run_ours.py \
                    --dataset ${DATASET} \
                    --label_smoothing 0.0 \
                    --fold ${fold} \
                    --split_csv ${split_csv} \
                    --feature_dir ${FEAT_DIR} \
                    --output_dir ${outdir} \
                    --n_classes 2 --epoch ${EPOCHS} --seed ${SEED} \
                    --use_ier_patch --use_ahgr \
                    --patch_aux_gamma 0.1 --group_aux_gamma 0.1 \
                    --aux_warmup_epochs 5
            " 2>&1 | tee -a "${runner}"
            ;;
        ACMIL)
            cd "${WORKSPACE}/ACMIL/ACMIL"
            conda run -n "${CONDA_ENV}" bash -c "
                cd '${WORKSPACE}/ACMIL/ACMIL'
                python run_esca.py --fold ${fold} --split_csv ${split_csv} \
                    --feature_dir ${FEAT_DIR} --output_dir ${outdir} \
                    --epoch ${EPOCHS} --lr 1e-4 --seed ${SEED} --num_workers 0
            " 2>&1 | tee -a "${runner}"
            ;;
        IBMIL)
            cd "${WORKSPACE}/IBMIL/IBMIL"
            conda run -n "${CONDA_ENV}" bash -c "
                cd '${WORKSPACE}/IBMIL/IBMIL'
                python train_esca.py --fold ${fold} --split_csv ${split_csv} \
                    --feature_dir ${FEAT_DIR} --output_dir ${outdir} \
                    --epoch ${EPOCHS} --lr 1e-4 --seed ${SEED} --num_workers 0
            " 2>&1 | tee -a "${runner}"
            ;;
        MambaMIL)
            cd "${WORKSPACE}/MambaMIL/MambaMIL"
            conda run -n "${CONDA_ENV}" bash -c "
                cd '${WORKSPACE}/MambaMIL/MambaMIL'
                python run_esca.py --fold ${fold} --split_csv ${split_csv} \
                    --feature_dir ${FEAT_DIR} --output_dir ${outdir} \
                    --epoch ${EPOCHS} --lr 1e-4 --mambamil_rate 10 \
                    --mambamil_layer 2 --mambamil_type SRMamba \
                    --seed ${SEED} --num_workers 0
            " 2>&1 | tee -a "${runner}"
            ;;
        TransMIL)
            cd "${WORKSPACE}/TransMIL/TransMIL"
            conda run -n "${CONDA_ENV}" bash -c "
                cd '${WORKSPACE}/TransMIL/TransMIL'
                python run_esca.py --fold ${fold} --split_csv ${split_csv} \
                    --feature_dir ${FEAT_DIR} --output_dir ${outdir} \
                    --epoch ${EPOCHS} --lr 2e-4 --seed ${SEED} --num_workers 0
            " 2>&1 | tee -a "${runner}"
            ;;
        DSMIL)
            cd "${WORKSPACE}/dsmil-wsi"
            conda run -n "${CONDA_ENV}" bash -c "
                cd '${WORKSPACE}/dsmil-wsi'
                python run_esca_uni.py --fold ${fold} --split_csv ${split_csv} \
                    --feature_dir ${FEAT_DIR} --output_dir ${outdir} \
                    --epoch ${EPOCHS} --lr 2e-4 --seed ${SEED} --num_workers 0
            " 2>&1 | tee -a "${runner}"
            ;;
        GMMamba)
            cd "${WORKSPACE}/GMMamba/GMMamba"
            conda run -n "${CONDA_ENV}" bash -c "
                cd '${WORKSPACE}/GMMamba/GMMamba'
                python run_esca.py --fold ${fold} --split_csv ${split_csv} \
                    --feature_dir ${FEAT_DIR} --output_dir ${outdir} \
                    --epoch ${EPOCHS} --seed ${SEED} --num_subbags 10 \
                    --mask_ratio 0.3 --n_classes 2
            " 2>&1 | tee -a "${runner}"
            ;;
        *)
            log_run "[WARN] bỏ qua method không biết: ${method}"
            return 1
            ;;
    esac

    if [ -f "${outdir}/predictions.csv" ]; then
        conda run -n "${CONDA_ENV}" python "${WORKSPACE}/common_evaluator.py" \
            --pred_csv "${outdir}/predictions.csv" \
            --split_csv "${split_csv}" \
            --output_json "${outdir}/metrics.json" \
            --split test 2>&1 | tee -a "${runner}"
    else
        log_run "[FAIL] predictions.csv không có cho ${method} fold${fold}"
    fi
}

total=0
for m in ${METHODS}; do
    for f in ${FOLDS}; do
        total=$((total+1))
        log_run ">>> ${m} fold${f} ($total)"
        run_one "${m}" "${f}"
    done
done
log_run "=== XONG toàn bộ: ${total} runs -> ${ROOT_OUT} ==="
