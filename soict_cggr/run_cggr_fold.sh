#!/usr/bin/env bash
# =============================================================================
# run_cggr_fold.sh — CGGR confirmatory protocol for ONE fold (Stage 14/15).
#
# Pipeline (per fold), matching the idea card + target_result_contract.md:
#   Phase A: generate LOO labels from the canonical AHGR checkpoint on TRAIN
#            slides -> train phi_topk -> save router (cggr_fold<f>/)
#   Phase B: router-integrated re-training (warm-start from canonical AHGR
#            checkpoint, --router cggr) -> best_model.pth + predictions.csv
#   Phase C (re-calibration, single round): regenerate LOO labels from the
#            re-trained head -> re-train phi -> save router_v2 -> re-run Phase B
#
# Usage: bash soict_cggr/run_cggr_fold.sh <FOLD> [OUT_ROOT]
# Output: <OUT_ROOT>/cggr_fold<FOLD>/  (Phase A router + B/C run dirs)
# =============================================================================
set -euo pipefail

FOLD=${1:?usage: run_cggr_fold.sh <FOLD> [OUT_ROOT]}
OUT_ROOT=${2:-/mnt/data/minhtt/Gmmamba_ours/results/cggr}
WORKSPACE=/mnt/data/minhtt/Gmmamba_ours
CONDA_ENV=gmmamba
export PYTHONPATH="${WORKSPACE}/GMMamba/GMMamba:${WORKSPACE}/MambaMIL/MambaMIL:${PYTHONPATH:-}"
export MAMBA_BACKEND=native

SPLIT="${WORKSPACE}/splits/canonical/TCGA-Lung/fold_${FOLD}.csv"
FEATDIR="${WORKSPACE}/data/TCGA-Lung/all_features"
CKPT="${WORKSPACE}/results/canonical/TCGA-Lung/hier_seed42_fold${FOLD}/best_model.pth"
ROOT="${OUT_ROOT}/cggr_fold${FOLD}"
RUN1="${ROOT}/run_v1"
RUN2="${ROOT}/run_v2"
R1_ROUTER="${ROOT}/router_v1"
R2_ROUTER="${ROOT}/router_v2"

mkdir -p "${ROOT}" "${RUN1}" "${RUN2}"

log() { echo "[$(date '+%F %T')] $*"; }

run_phaseB() {
    local router_dir="$1" out_dir="$2"
    # Resume support: if a last_model.pth exists, drop --force_rerun so the run
    # continues from its atomic per-epoch snapshot (args-hash guarded).
    local extra=()
    if [ -f "${out_dir}/last_model.pth" ]; then
        extra=()
    else
        extra=(--force_rerun)
    fi
    conda run -n "${CONDA_ENV}" python "${WORKSPACE}/Meta_Ours/run_ours.py" \
        --dataset TCGA-Lung --label_smoothing 0.0 \
        --fold "${FOLD}" \
        --split_csv "${SPLIT}" \
        --feature_dir "${FEATDIR}" \
        --output_dir "${out_dir}" \
        --n_classes 2 --epoch 100 --seed 42 \
        --use_ier_patch --router cggr \
        --cggr_router_dir "${router_dir}" \
        --init_from_checkpoint "${CKPT}" \
        --patch_aux_gamma 0.1 --aux_warmup_epochs 5 \
        "${extra[@]}" 2>&1
}

# ── Phase A: build router_v1 from the canonical AHGR checkpoint ───────────
if [ -f "${R1_ROUTER}/cfg.json" ]; then
    log "fold ${FOLD} — Phase A SKIP: router_v1 already exists"
else
    log "fold ${FOLD} — Phase A: LOO labels + phi_topk router from canonical ckpt"
    conda run -n "${CONDA_ENV}" python "${WORKSPACE}/Meta_Ours/cggr/prepare_fold_router.py" \
        --fold "${FOLD}" --out "${ROOT}" --k 3 --device cuda 2>&1 \
        | tee "${ROOT}/phaseA.log"
    rm -rf "${R1_ROUTER}"
    mv "${ROOT}/cggr_fold${FOLD}" "${R1_ROUTER}"
    ls "${R1_ROUTER}/cfg.json" >/dev/null 2>&1 || { log "FATAL: router_v1 cfg.json missing"; exit 1; }
fi

# ── Phase B v1: router-integrated re-training ─────────────────────────────
if [ -f "${RUN1}/metrics.json" ]; then
    log "fold ${FOLD} — Phase B v1 SKIP: run_v1 already has metrics.json"
else
    log "fold ${FOLD} — Phase B v1: router-integrated re-training (warm start)"
    run_phaseB "${R1_ROUTER}" "${RUN1}" | tee "${ROOT}/phaseB_v1.log"
    [ -f "${RUN1}/metrics.json" ] || { log "FATAL: run_v1 metrics.json missing after Phase B v1"; exit 1; }
fi

# ── Phase C + Phase B v2: single re-calibration round ─────────────────────
if [ -f "${RUN2}/metrics.json" ]; then
    log "fold ${FOLD} — Phase B v2 SKIP: run_v2 already has metrics.json"
elif [ -f "${RUN1}/best_model.pth" ]; then
    log "fold ${FOLD} — Phase C: re-calibration (regenerate LOO labels from re-trained head)"
    conda run -n "${CONDA_ENV}" python "${WORKSPACE}/Meta_Ours/cggr/prepare_fold_router.py" \
        --fold "${FOLD}" --out "${ROOT}" --k 3 --device cuda \
        --init_from_checkpoint "${RUN1}/best_model.pth" 2>&1 \
        | tee "${ROOT}/phaseC.log" || log "phase C router regen skipped/failed"
    rm -rf "${R2_ROUTER}"
    if [ -d "${ROOT}/cggr_fold${FOLD}" ]; then
        mv "${ROOT}/cggr_fold${FOLD}" "${R2_ROUTER}"
    fi
    if [ -f "${R2_ROUTER}/cfg.json" ]; then
        log "fold ${FOLD} — Phase B v2: re-calibrated router"
        run_phaseB "${R2_ROUTER}" "${RUN2}" | tee "${ROOT}/phaseB_v2.log"
        [ -f "${RUN2}/metrics.json" ] || { log "FATAL: run_v2 metrics.json missing after Phase B v2"; exit 1; }
    else
        log "fold ${FOLD} — WARN: no router_v2 (Phase C failed); keeping v1 result only"
    fi
else
    log "fold ${FOLD} — no best_model.pth in v1 (last-epoch only); skipping Phase C"
fi

log "fold ${FOLD} — DONE"
