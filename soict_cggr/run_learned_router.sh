#!/usr/bin/env bash
# =============================================================================
# run_learned_router.sh — Learned-soft-weighting AHGR (--router_mode learned)
# on TCGA-Lung folds (default 0 1). Sequential on single GPU.
#
# Matches the CANONICAL launch exactly: env vars set BEFORE python inside conda
# run (provenance of results/canonical/.../provenance.yaml).
#
# Usage:
#   bash soict_cggr/run_learned_router.sh 2>&1 | tee soict_cggr/learned_router.log
#   FOLDS="0 1 2" bash soict_cggr/run_learned_router.sh
#   FRESH=1 FOLDS="0" bash soict_cggr/run_learned_router.sh  # explicit restart
# =============================================================================
set -uo pipefail
WORKSPACE=/mnt/data/minhtt/Gmmamba_ours
CONDA_ENV=gmmamba
OUT_ROOT="${WORKSPACE}/results/learned_router"
FOLDS=${FOLDS:-"0 1"}
FRESH=${FRESH:-0}

log() { echo "[$(date '+%F %T')] $*"; }

for fold in ${FOLDS}; do
    out="${OUT_ROOT}/hier_learned_seed42_fold${fold}"
    # Resume is the safe default. A fresh restart must be explicit, and the
    # previous run is renamed instead of being destroyed.
    if [ "${FRESH}" = "1" ] && [ -d "${out}" ]; then
        backup="${out}.restart_$(date '+%Y%m%d_%H%M%S')"
        mv "${out}" "${backup}"
        log "fold ${fold}: moved previous output to ${backup}"
    fi
    mkdir -p "${out}"

    log "fold ${fold} start -> ${out}"
    if ! conda run -n "${CONDA_ENV}" \
            env PYTHONPATH="${WORKSPACE}/GMMamba/GMMamba:${WORKSPACE}/MambaMIL/MambaMIL:" \
                MAMBA_BACKEND=native \
            python "${WORKSPACE}/Meta_Ours/run_ours.py" \
                --dataset TCGA-Lung --label_smoothing 0.0 \
                --fold "${fold}" \
                --split_csv "${WORKSPACE}/splits/canonical/TCGA-Lung/fold_${fold}.csv" \
                --feature_dir "${WORKSPACE}/data/TCGA-Lung/all_features" \
                --output_dir "${out}" \
                --n_classes 2 --epoch 100 --seed 42 \
                --use_ier_patch --use_ahgr --router_mode learned \
                --patch_aux_gamma 0.1 --group_aux_gamma 0.1 \
                --aux_warmup_epochs 5; then
        log "fold ${fold} FAILED (exit $?)"
        exit 1
    fi
    if [ ! -f "${out}/metrics.json" ]; then
        log "fold ${fold} FAILED: metrics.json missing after run"
        exit 1
    fi
    log "fold ${fold} done -> ${out}/metrics.json"
done
log "ALL LEARNED ROUTER FOLDS DONE"
