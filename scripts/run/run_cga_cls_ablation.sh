#!/bin/bash
# Ablation: GMMamba + CGA + cls token only (no entropy reweighting, no label smoothing)
# Compares against Full AHGR to isolate the class token's contribution.
# Runs 5-fold on TCGA-ESCA (UNI2-h) then TCGA-Lung.

set -eo pipefail

CONFIG=cga_cls_only
EPOCH=100
BASE=/home/minhtt/Gmmamba_ours

log() { echo "[$(date '+%H:%M:%S')] $*"; }

run_dataset() {
    local DATASET=$1
    log "=== Starting ${DATASET} — ${CONFIG} ==="
    for FOLD in 0 1 2 3 4; do
        log "--- ${DATASET} Fold ${FOLD} ---"
        conda run -n gmmamba bash "${BASE}/run_ours_gmmamba_dataset.sh" "$DATASET" "$FOLD" "$EPOCH" "$CONFIG"
        log "--- ${DATASET} Fold ${FOLD} done ---"
    done
    log "=== ${DATASET} complete ==="
}

run_dataset TCGA-ESCA

log "ESCA done. Results in:"
log "  ${BASE}/results/Ours-GMMamba/TCGA-ESCA/fold_*/cga_cls_only/"
log "Run Lung separately if ESCA results look good."
