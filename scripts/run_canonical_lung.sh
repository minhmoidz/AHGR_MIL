#!/usr/bin/env bash
# Canonical TCGA-Lung launcher (HIER-MIL), phased.
#
#   bash scripts/run_canonical_lung.sh                  # P1 only (default)
#   bash scripts/run_canonical_lung.sh --p2             # P1 + P2 (hier_random)
#   bash scripts/run_canonical_lung.sh --p3             # P1 + P3 (SOTA baselines)
#   bash scripts/run_canonical_lung.sh --p2 --p3
#   bash scripts/run_canonical_lung.sh --dry-run        # print only; NO side effects
#
# P1  routing claim: ier, hier, hier_identity x5 folds = 15 runs
# P2  strengthen:    hier_random x5 folds = 5 runs
# P3  SOTA table:    ACMIL (f1-4), DSMIL (f1-4), TransMIL (f0-4) = 15 runs
#
# Every job runs through scripts/run_with_provenance.sh with an explicit
# --model-family marker. HIER/IER/uniform use Meta_Ours/run_ours.py (which has
# NO --model option); ACMIL/DSMIL/TransMIL use their own real runners.
#
# Fail-closed scheduler:
#   - tracks PID -> OUT_DIR;
#   - on a child job failure: stops launching new jobs, waits for and reports
#     the already-running child jobs, writes failure status, exits non-zero;
#   - never retries automatically.
#
# Output naming matches audit/CANONICAL_LUNG_RUN_MATRIX.md.

set -euo pipefail

source scripts/env.sh

MAX_JOBS=${MAX_JOBS:-1}
DRY_RUN=false
P2=false
P3=false
for a in "$@"; do
    case "$a" in
        --dry-run) DRY_RUN=true ;;
        --p2)      P2=true ;;
        --p3)      P3=true ;;
        *) echo "Unknown arg: $a" >&2; exit 2 ;;
    esac
done

if [ "$DRY_RUN" = true ]; then
    echo "=== DRY RUN MODE (no side effects) ==="
fi
echo "=== Phases: P1=on (ier/hier/hier_identity) P2=$P2 P3=$P3 ==="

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
    dst="results/_archive/prelaunch_partial/results/canonical/TCGA-Lung/$(basename "$out")_partial_$(date +%s)"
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
# P1: routing claim (ier / hier / hier_identity)
# ────────────────────────────────────────────────────────────────────────────

# IER (true BiMamba): IER-Patch only
for fold in 0 1 2 3 4; do
    out="results/canonical/TCGA-Lung/ier_seed42_fold${fold}"
    submit "$out" hier "Meta_Ours/run_ours.py" "$SPLIT_DIR/fold_${fold}.csv" \
        "$(expected_test_rows "$SPLIT_DIR/fold_${fold}.csv")" \
        conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
        python Meta_Ours/run_ours.py \
        --dataset TCGA-Lung --label_smoothing 0.0 --fold "$fold" \
        --split_csv "$SPLIT_DIR/fold_${fold}.csv" \
        --feature_dir "$FEAT_DIR" \
        --output_dir "$out" \
        --n_classes 2 --epoch 100 --seed 42 \
        --use_ier_patch \
        --patch_aux_gamma 0.1 \
        --aux_warmup_epochs 5
done

# HIER (true BiMamba): IER-Patch + AHGR (learned routing)
for fold in 0 1 2 3 4; do
    out="results/canonical/TCGA-Lung/hier_seed42_fold${fold}"
    submit "$out" hier "Meta_Ours/run_ours.py" "$SPLIT_DIR/fold_${fold}.csv" \
        "$(expected_test_rows "$SPLIT_DIR/fold_${fold}.csv")" \
        conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
        python Meta_Ours/run_ours.py \
        --dataset TCGA-Lung --label_smoothing 0.0 --fold "$fold" \
        --split_csv "$SPLIT_DIR/fold_${fold}.csv" \
        --feature_dir "$FEAT_DIR" \
        --output_dir "$out" \
        --n_classes 2 --epoch 100 --seed 42 \
        --use_ier_patch --use_ahgr \
        --patch_aux_gamma 0.1 --group_aux_gamma 0.1 \
        --aux_warmup_epochs 5
done

# HIER-IDENTITY control: same IER+AHGR aux supervision, applied routing forced to 1
for fold in 0 1 2 3 4; do
    out="results/canonical/TCGA-Lung/hier_identity_seed42_fold${fold}"
    submit "$out" hier "Meta_Ours/run_ours.py" "$SPLIT_DIR/fold_${fold}.csv" \
        "$(expected_test_rows "$SPLIT_DIR/fold_${fold}.csv")" \
        conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
        python Meta_Ours/run_ours.py \
        --dataset TCGA-Lung --label_smoothing 0.0 --fold "$fold" \
        --split_csv "$SPLIT_DIR/fold_${fold}.csv" \
        --feature_dir "$FEAT_DIR" \
        --output_dir "$out" \
        --n_classes 2 --epoch 100 --seed 42 \
        --use_ier_patch --use_ahgr --ahgr_identity \
        --patch_aux_gamma 0.1 --group_aux_gamma 0.1 \
        --aux_warmup_epochs 5
done

# ────────────────────────────────────────────────────────────────────────────
# P2: hier_random (random entropy routing)
# ────────────────────────────────────────────────────────────────────────────
if [ "$P2" = true ]; then
    for fold in 0 1 2 3 4; do
        out="results/canonical/TCGA-Lung/hier_random_seed42_fold${fold}"
        submit "$out" hier "Meta_Ours/run_ours.py" "$SPLIT_DIR/fold_${fold}.csv" \
            "$(expected_test_rows "$SPLIT_DIR/fold_${fold}.csv")" \
            conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
            python Meta_Ours/run_ours.py \
            --dataset TCGA-Lung --label_smoothing 0.0 --fold "$fold" \
            --split_csv "$SPLIT_DIR/fold_${fold}.csv" \
            --feature_dir "$FEAT_DIR" \
            --output_dir "$out" \
            --n_classes 2 --epoch 100 --seed 42 \
            --use_ier_patch --use_ahgr --use_random_routing \
            --patch_aux_gamma 0.1 --group_aux_gamma 0.1 \
            --aux_warmup_epochs 5
    done
fi

# ────────────────────────────────────────────────────────────────────────────
# P3: SOTA baselines (canonical splits)
# ────────────────────────────────────────────────────────────────────────────
if [ "$P3" = true ]; then
    # ACMIL (f1-f4; f0 legacy retained)
    for fold in 1 2 3 4; do
        out="results/canonical/TCGA-Lung/ACMIL_seed42_fold${fold}"
        submit "$out" ACMIL "ACMIL/ACMIL/run_esca.py" "$SPLIT_DIR/fold_${fold}.csv" \
            "$(expected_test_rows "$SPLIT_DIR/fold_${fold}.csv")" \
            conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
            python ACMIL/ACMIL/run_esca.py \
            --fold "$fold" \
            --split_csv "$SPLIT_DIR/fold_${fold}.csv" \
            --feature_dir "$FEAT_DIR" \
            --output_dir "$out" \
            --epoch 100 --seed 42 --label_smoothing 0.0 --num_workers 0
    done

    # DSMIL (f1-f4; f0 legacy retained)
    for fold in 1 2 3 4; do
        out="results/canonical/TCGA-Lung/DSMIL_seed42_fold${fold}"
        submit "$out" DSMIL "dsmil-wsi/run_esca_uni.py" "$SPLIT_DIR/fold_${fold}.csv" \
            "$(expected_test_rows "$SPLIT_DIR/fold_${fold}.csv")" \
            conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
            python dsmil-wsi/run_esca_uni.py \
            --fold "$fold" \
            --split_csv "$SPLIT_DIR/fold_${fold}.csv" \
            --feature_dir "$FEAT_DIR" \
            --output_dir "$out" \
            --epoch 100 --seed 42 --label_smoothing 0.0 --num_workers 0
    done

    # TransMIL (f0-f4)
    for fold in 0 1 2 3 4; do
        out="results/canonical/TCGA-Lung/TransMIL_seed42_fold${fold}"
        submit "$out" TransMIL "TransMIL/TransMIL/run_esca.py" "$SPLIT_DIR/fold_${fold}.csv" \
            "$(expected_test_rows "$SPLIT_DIR/fold_${fold}.csv")" \
            conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
            python TransMIL/TransMIL/run_esca.py \
            --fold "$fold" \
            --split_csv "$SPLIT_DIR/fold_${fold}.csv" \
            --feature_dir "$FEAT_DIR" \
            --output_dir "$out" \
            --epoch 100 --seed 42 --label_smoothing 0.0 --num_workers 0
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
