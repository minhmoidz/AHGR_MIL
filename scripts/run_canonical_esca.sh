#!/usr/bin/env bash
# Canonical TCGA-ESCA control launcher (HIER-MIL), phased.
#
#   bash scripts/run_canonical_esca.sh               # P1 only (default)
#   bash scripts/run_canonical_esca.sh --p2          # P1 + P2 (hier_random)
#   bash scripts/run_canonical_esca.sh --dry-run     # print only; NO side effects
#
# P1  hier_identity control x5 folds = 5 runs
# P2  hier_random control     x5 folds = 5 runs
#
# ESCA main model (hier) already exists as p5_esca abl2_nowarmup (IER+AHGR,
# gamma 0.01, aux_warmup 0, LS 0, seed 42). Controls MUST mirror those exact
# flags and only toggle --ahgr_identity / --use_random_routing.
#
# Every job runs through scripts/run_with_provenance.sh with --model-family hier.
# Fail-closed scheduler: same semantics as run_canonical_lung.sh.

set -euo pipefail

source scripts/env.sh

MAX_JOBS=${MAX_JOBS:-1}
DRY_RUN=false
P2=false
for a in "$@"; do
    case "$a" in
        --dry-run) DRY_RUN=true ;;
        --p2)      P2=true ;;
        *) echo "Unknown arg: $a" >&2; exit 2 ;;
    esac
done

ESCA_SPLIT_DIR="splits/TCGA-ESCA"
ESCA_FEAT_DIR="data/TCGA-ESCA/features"

if [ "$DRY_RUN" = true ]; then
    echo "=== DRY RUN MODE (no side effects) ==="
fi
echo "=== Phases: P1=on (hier_identity) P2=$P2 ==="

declare -a PIDS=()
declare -A PID_OUT=()
declare -A PID_RUNID=()
FAILED=false
RUN_N=0

drop_pid() {
    local p="$1"
    local new=()
    local pid
    for pid in "${PIDS[@]}"; do
        if [ "$pid" != "$p" ]; then
            new+=("$pid")
        fi
    done
    PIDS=("${new[@]}")
    unset 'PID_OUT[$p]' 'PID_RUNID[$p]'
}

expected_test_rows() {
    python3 - "$1" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("split") == "test"]
print(len(rows))
PY
}

out_status() {
    local out="$1" expected="$2"
    if [ ! -e "$out" ]; then
        echo "free"
    elif [ -d "$out" ] && [ -z "$(ls -A "$out" 2>/dev/null)" ]; then
        echo "partial_empty"
    elif [ -f "$out/provenance.yaml" ] && [ -f "$out/config.yaml" ] && \
         [ -f "$out/metrics.json" ] && [ -f "$out/predictions.csv" ]; then
        local rows
        rows=$(python3 -c "import csv,sys; print(len([r for r in csv.DictReader(open('$out/predictions.csv'))]))" 2>/dev/null || echo "NA")
        if [ "$rows" = "$expected" ]; then
            echo "complete"
        else
            echo "partial_incomplete"
        fi
    else
        echo "partial_incomplete"
    fi
}

quarantine() {
    local out="$1"
    local ts dst
    ts=$(date --utc +%FT%TZ)
    dst="results/_archive/prelaunch_partial/results/canonical/TCGA-ESCA/$(basename "$out")_partial_$(date +%s)"
    mkdir -p "$(dirname "$dst")"
    mv "$out" "$dst"
    echo "$ts,$out,$dst,partial/incomplete output present before approved launch,QUARANTINED" >> audit/MOVE_LOG.csv
    echo "[QUARANTINE] $out -> $dst (logged in audit/MOVE_LOG.csv)"
}

submit() {
    local out="$1" family="$2" runner="$3" split_file="$4" expected="$5"
    shift 5
    local cmd=("$@")

    RUN_N=$((RUN_N + 1))
    local run_id
    run_id=$(printf 'run-%03d' "$RUN_N")

    local split_sha
    split_sha=$(sha256sum "$split_file" | awk '{print $1}')

    if [ "$DRY_RUN" = true ]; then
        local cmd_str
        cmd_str=$(printf '%q ' "${cmd[@]}")
        echo "DRY RUN: run_id=$run_id out=$out family=$family runner=$runner"
        echo "         split=$split_file sha256=$split_sha expected_test_rows=$expected"
        echo "         cmd: $cmd_str"
        return
    fi

    local st
    st=$(out_status "$out" "$expected")
    if [ "$st" = "complete" ]; then
        echo "[SKIP] $run_id $out already complete (all required files + $expected test rows)."
        return
    fi
    if [ "$st" != "free" ]; then
        echo "[QUARANTINE] $run_id $out status=$st"
        quarantine "$out"
    fi

    if [ "$FAILED" = true ]; then
        echo "[SKIP] $run_id not launched because a prior job failed."
        return
    fi

    while [ "${#PIDS[@]}" -ge "$MAX_JOBS" ]; do
        local done_pid
        if ! wait -n -p done_pid "${PIDS[@]}"; then
            FAILED=true
            echo "[FATAL] Job ${PID_RUNID[$done_pid]:-unknown} (out_dir=${PID_OUT[$done_pid]:-unknown}) failed."
        fi
        drop_pid "$done_pid"
    done

    if [ "$FAILED" = true ]; then
        echo "[SKIP] $run_id not launched because a prior job failed."
        return
    fi

    echo "[LAUNCH] $run_id -> $out (family=$family)"
    scripts/run_with_provenance.sh --model-family "$family" "$out" "${cmd[@]}" &
    local pid=$!
    PIDS+=("$pid")
    PID_OUT[$pid]="$out"
    PID_RUNID[$pid]="$run_id"
}

# ────────────────────────────────────────────────────────────────────────────
# P1: hier_identity (mirrors abl2_nowarmup flags + --ahgr_identity)
# ────────────────────────────────────────────────────────────────────────────
for fold in 0 1 2 3 4; do
    out="results/canonical/TCGA-ESCA/hier_identity_seed42_fold${fold}"
    submit "$out" hier "Meta_Ours/run_ours.py" "$ESCA_SPLIT_DIR/fold_${fold}.csv" \
        "$(expected_test_rows "$ESCA_SPLIT_DIR/fold_${fold}.csv")" \
        conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
        python Meta_Ours/run_ours.py \
        --dataset TCGA-ESCA --label_smoothing 0.0 --fold "$fold" \
        --split_csv "$ESCA_SPLIT_DIR/fold_${fold}.csv" \
        --feature_dir "$ESCA_FEAT_DIR" \
        --output_dir "$out" \
        --n_classes 2 --epoch 100 --seed 42 \
        --use_ier_patch --use_ahgr --ahgr_identity \
        --patch_aux_gamma 0.01 --group_aux_gamma 0.01 \
        --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 \
        --aux_warmup_epochs 0
done

# ────────────────────────────────────────────────────────────────────────────
# P2: hier_random (mirrors abl2_nowarmup flags + --use_random_routing)
# ────────────────────────────────────────────────────────────────────────────
if [ "$P2" = true ]; then
    for fold in 0 1 2 3 4; do
        out="results/canonical/TCGA-ESCA/hier_random_seed42_fold${fold}"
        submit "$out" hier "Meta_Ours/run_ours.py" "$ESCA_SPLIT_DIR/fold_${fold}.csv" \
            "$(expected_test_rows "$ESCA_SPLIT_DIR/fold_${fold}.csv")" \
            conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
            python Meta_Ours/run_ours.py \
            --dataset TCGA-ESCA --label_smoothing 0.0 --fold "$fold" \
            --split_csv "$ESCA_SPLIT_DIR/fold_${fold}.csv" \
            --feature_dir "$ESCA_FEAT_DIR" \
            --output_dir "$out" \
            --n_classes 2 --epoch 100 --seed 42 \
            --use_ier_patch --use_ahgr --use_random_routing \
            --patch_aux_gamma 0.01 --group_aux_gamma 0.01 \
            --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 \
            --aux_warmup_epochs 0
    done
fi

# ────────────────────────────────────────────────────────────────────────────
# Final drain: wait for all still-running child jobs.
# ────────────────────────────────────────────────────────────────────────────
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAILED=true
        echo "[FATAL] Job ${PID_RUNID[$pid]:-unknown} (out_dir=${PID_OUT[$pid]:-unknown}) failed."
    fi
done

if [ "$DRY_RUN" = true ]; then
    echo "DRY RUN FINISHED. Total jobs: $RUN_N"
else
    if [ "$FAILED" = true ]; then
        echo "[RESULT] One or more jobs failed. Launcher exits non-zero. No retry."
        exit 1
    fi
    echo "[RESULT] All submitted jobs finished successfully."
fi
