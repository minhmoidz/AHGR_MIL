#!/usr/bin/env bash
# Provenance wrapper for canonical HIER-MIL runs.
#
# Usage:
#   scripts/run_with_provenance.sh [--model-family FAMILY] <out_dir> <command...>
#
#   FAMILY   : hier (default) | ACMIL | DSMIL | TransMIL
#              - hier jobs require the resolved backbone to be exactly
#                mamba.mamba_ssm.modules.bimamba.BiMamba (fail-closed).
#              - ACMIL/DSMIL/TransMIL record model_backbone=not_applicable_to_bimamba
#                but the environment must still be proven vendor-BiMamba-capable.
#
# All binding/torch/mamba_ssm checks execute inside the gmmamba conda env via:
#   conda run -n "$CONDA_ENV" env PYTHONPATH=... MAMBA_BACKEND=... python ...
#
# Environment (normally provided by `source scripts/env.sh`):
#   CONDA_ENV (default gmmamba), REPO (default /home/minhtt/Gmmamba_ours),
#   PYTHONPATH, MAMBA_BACKEND (default native).

set -euo pipefail

MODEL_FAMILY="hier"
if [[ "${1:-}" == "--model-family" ]]; then
    MODEL_FAMILY="${2:-}"
    if [ -z "$MODEL_FAMILY" ]; then
        echo "[PROVENANCE FATAL] --model-family requires a value." >&2
        exit 1
    fi
    shift 2
fi

if [ "$#" -lt 2 ]; then
    echo "Usage: scripts/run_with_provenance.sh [--model-family FAMILY] <out_dir> <command...>" >&2
    exit 1
fi

OUT_DIR="$1"
shift
CMD=("$@")

if [ -d "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR")" ]; then
    echo "[PROVENANCE FATAL] Directory $OUT_DIR already exists and is not empty. Refusing to resume/overwrite." >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
PROV_FILE="$OUT_DIR/provenance.yaml"
TRAIN_LOG="$OUT_DIR/train.log"

: "${CONDA_ENV:=gmmamba}"
: "${MAMBA_BACKEND:=native}"
: "${REPO:=/home/minhtt/Gmmamba_ours}"
PYTHONPATH_ENV="${PYTHONPATH:-}"

RUN_ID=$(uuidgen 2>/dev/null || printf 'run-%s-%s' "$RANDOM" "$RANDOM")
START_UTC=$(date --utc +%FT%TZ)
START_EPOCH=$(date +%s)
HOST=$(hostname)

# ── Git state ──────────────────────────────────────────────────────────────
GIT_ROOT_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo "unknown")
if [ -z "$(git -C "$REPO" status --porcelain 2>/dev/null)" ]; then
    GIT_ROOT_DIRTY=false
else
    GIT_ROOT_DIRTY=true
fi
GIT_META_SHA=$(git -C "$REPO/Meta_Ours" rev-parse HEAD 2>/dev/null || echo "unknown")
if [ -z "$(git -C "$REPO/Meta_Ours" status --porcelain 2>/dev/null)" ]; then
    GIT_META_DIRTY=false
else
    GIT_META_DIRTY=true
fi

# ── Python / torch facts (gmmamba env) ─────────────────────────────────────
PY_EXEC=$(conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH_ENV" MAMBA_BACKEND="$MAMBA_BACKEND" \
    python -c 'import sys; print(sys.executable)' 2>/dev/null || echo "unknown")
PY_VER=$(conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH_ENV" MAMBA_BACKEND="$MAMBA_BACKEND" \
    python --version 2>/dev/null || echo "unknown")
TORCH_VER=$(conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH_ENV" MAMBA_BACKEND="$MAMBA_BACKEND" \
    python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo "unknown")

# ── Backbone / mamba_ssm binding check (must run inside gmmamba env) ───────
BINDING_SCRIPT='
import sys
try:
    import models.IMM as m
    import importlib
    bi_module = m.BiMamba.__module__
    bi = bi_module + "." + m.BiMamba.__name__
    mod = importlib.import_module(bi_module)
    mfile = getattr(mod, "__file__", "unknown")
    try:
        import mamba_ssm
        mver = getattr(mamba_ssm, "__version__", "no-version")
        mpkg = getattr(mamba_ssm, "__file__", "unknown")
    except Exception:
        mver = "unknown"
        mpkg = "unknown"
    print("RESOLVED_BACKBONE=" + bi)
    print("BIMAMBA_MODULE_FILE=" + mfile)
    print("MAMBA_SSM_VERSION=" + mver)
    print("MAMBA_SSM_FILE=" + mpkg)
except Exception as e:
    print("RESOLVED_BACKBONE=UNRESOLVED")
    print("BIMAMBA_MODULE_FILE=UNRESOLVED")
    print("MAMBA_SSM_VERSION=unknown")
    print("MAMBA_SSM_FILE=unknown")
    print("RESOLVE_ERROR=" + repr(e))
    sys.exit(3)
'
BINDING_STATUS=0
BINDING_OUT=$(conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH_ENV" MAMBA_BACKEND="$MAMBA_BACKEND" \
    python -c "$BINDING_SCRIPT" 2>/dev/null) || BINDING_STATUS=$?

RESOLVED_BACKBONE="UNRESOLVED"
BIMAMBA_MODULE_FILE="UNRESOLVED"
MAMBA_SSM_VERSION="unknown"
MAMBA_SSM_FILE="unknown"
while IFS='=' read -r _key _val; do
    case "$_key" in
        RESOLVED_BACKBONE) RESOLVED_BACKBONE="$_val" ;;
        BIMAMBA_MODULE_FILE) BIMAMBA_MODULE_FILE="$_val" ;;
        MAMBA_SSM_VERSION) MAMBA_SSM_VERSION="$_val" ;;
        MAMBA_SSM_FILE) MAMBA_SSM_FILE="$_val" ;;
    esac
done <<< "$BINDING_OUT"

EXPECTED_BACKBONE="mamba.mamba_ssm.modules.bimamba.BiMamba"

SHA_IMM=$(sha256sum "$REPO/GMMamba/GMMamba/models/IMM.py" 2>/dev/null | awk '{print $1}' || echo "unknown")
SHA_VENDORED=$(sha256sum "$REPO/MambaMIL/MambaMIL/mamba/mamba_ssm/modules/bimamba.py" 2>/dev/null | awk '{print $1}' || echo "unknown")

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null || echo "No GPU or nvidia-smi failed")

ESCAPED_CMD=$(printf '%q ' "${CMD[@]}")
ESCAPED_CMD="${ESCAPED_CMD% }"

finalize() {
    local st="$1"
    local end_utc end_epoch sec hrs
    end_utc=$(date --utc +%FT%TZ)
    end_epoch=$(date +%s)
    sec=$(( end_epoch - START_EPOCH ))
    hrs=$(LC_ALL=C awk -v s="$sec" 'BEGIN { printf "%.4f", s / 3600 }')
    cat <<EOF >> "$PROV_FILE"
end_utc: "$end_utc"
elapsed_sec: $sec
elapsed_hours: $hrs
exit_status: $st
EOF
}

abort() {
    local status="$1"
    shift
    echo "[PROVENANCE FATAL] $*" >&2
    finalize "$status"
    exit "$status"
}

write_provenance_header() {
    cat <<EOF > "$PROV_FILE"
run_id: "$RUN_ID"
start_utc: "$START_UTC"
host: "$HOST"
git_root_sha: "$GIT_ROOT_SHA"
git_root_dirty: $GIT_ROOT_DIRTY
git_meta_sha: "$GIT_META_SHA"
git_meta_dirty: $GIT_META_DIRTY
conda_env: "$CONDA_ENV"
python_executable: "$PY_EXEC"
python_version: "$PY_VER"
torch_version: "$TORCH_VER"
MAMBA_BACKEND: "$MAMBA_BACKEND"
PYTHONPATH: "$PYTHONPATH_ENV"
resolved_backbone: "$RESOLVED_BACKBONE"
resolved_bimamba_module_file: "$BIMAMBA_MODULE_FILE"
mamba_ssm_version: "$MAMBA_SSM_VERSION"
vendor_mamba_package_file: "$MAMBA_SSM_FILE"
sha256_IMM_py: "$SHA_IMM"
sha256_vendored_bimamba_py: "$SHA_VENDORED"
gpu_name: "$GPU_NAME"
command: "$ESCAPED_CMD"
EOF
}

# ── Fail-closed classification ─────────────────────────────────────────────
write_provenance_header

if [ "$BINDING_STATUS" -ne 0 ] || [ "$RESOLVED_BACKBONE" = "UNRESOLVED" ]; then
    MODEL_BACKBONE="unresolved_environment"
    RESOLVED_BIMAMBA_ENV="$RESOLVED_BACKBONE"
    cat <<EOF >> "$PROV_FILE"
model_backbone: "$MODEL_BACKBONE"
resolved_bimamba_environment: "$RESOLVED_BIMAMBA_ENV"
EOF
    abort 3 "Binding check failed or unresolved. Resolved backbone='$RESOLVED_BACKBONE', expected='$EXPECTED_BACKBONE'. Not executing target command."
fi

if [ "$RESOLVED_BACKBONE" != "$EXPECTED_BACKBONE" ]; then
    MODEL_BACKBONE="unresolved_environment"
    RESOLVED_BIMAMBA_ENV="$RESOLVED_BACKBONE"
    cat <<EOF >> "$PROV_FILE"
model_backbone: "$MODEL_BACKBONE"
resolved_bimamba_environment: "$RESOLVED_BIMAMBA_ENV"
EOF
    abort 3 "Resolved backbone '$RESOLVED_BACKBONE' is not the vendor '$EXPECTED_BACKBONE'. Not executing target command."
fi

if [ "$MODEL_FAMILY" = "hier" ]; then
    MODEL_BACKBONE="$RESOLVED_BACKBONE"
else
    MODEL_BACKBONE="not_applicable_to_bimamba"
fi
RESOLVED_BIMAMBA_ENV="$RESOLVED_BACKBONE"

cat <<EOF >> "$PROV_FILE"
model_backbone: "$MODEL_BACKBONE"
resolved_bimamba_environment: "$RESOLVED_BIMAMBA_ENV"
EOF

# ── Execute target command, always append end fields ───────────────────────
set +e
"${CMD[@]}" 2>&1 | tee "$TRAIN_LOG"
EXIT_STATUS=${PIPESTATUS[0]}
set -e

finalize "$EXIT_STATUS"
exit "$EXIT_STATUS"
