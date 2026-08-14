#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
TRAIN_ENTRYPOINT="${REPO_ROOT}/Meta_Ours/train_candidate_e_fold.py"
OUTPUT_ROOT="${REPO_ROOT}/results/CandidateE_v2"

usage() {
  cat <<'EOF'
Usage:
  run_candidate_e_v2.sh --run-id ID --stage smoke|proxy_a|proxy_replication \
    --variant VARIANT --protocol-id ID --dataset DATASET --fold FOLD --seed SEED \
    --epochs N --split-csv PATH --feature-dir PATH [--feature-manifest PATH] \
    [--baseline-metrics PATH] [--n-classes N] [--device DEVICE] [--resume]

Non-CE variants require --baseline-metrics from a matched CE run. The launcher
materializes a train+val-only split and a content-hashed H5 manifest in a staging
directory before starting the trainer. It never launches test inference.
EOF
}

RUN_ID=""; STAGE=""; VARIANT=""; PROTOCOL_ID=""; DATASET="TCGA-ESCA"
FOLD=""; SEED=""; EPOCHS=""; SPLIT_CSV=""; FEATURE_DIR=""; FEATURE_MANIFEST=""
BASELINE_METRICS=""; N_CLASSES="2"; DEVICE=""; RESUME="false"

while (($#)); do
  case "$1" in
    --run-id) RUN_ID="${2:?missing value for --run-id}"; shift 2 ;;
    --stage) STAGE="${2:?missing value for --stage}"; shift 2 ;;
    --variant) VARIANT="${2:?missing value for --variant}"; shift 2 ;;
    --protocol-id) PROTOCOL_ID="${2:?missing value for --protocol-id}"; shift 2 ;;
    --dataset) DATASET="${2:?missing value for --dataset}"; shift 2 ;;
    --fold) FOLD="${2:?missing value for --fold}"; shift 2 ;;
    --seed) SEED="${2:?missing value for --seed}"; shift 2 ;;
    --epochs) EPOCHS="${2:?missing value for --epochs}"; shift 2 ;;
    --split-csv) SPLIT_CSV="${2:?missing value for --split-csv}"; shift 2 ;;
    --feature-dir) FEATURE_DIR="${2:?missing value for --feature-dir}"; shift 2 ;;
    --feature-manifest) FEATURE_MANIFEST="${2:?missing value for --feature-manifest}"; shift 2 ;;
    --baseline-metrics) BASELINE_METRICS="${2:?missing value for --baseline-metrics}"; shift 2 ;;
    --n-classes) N_CLASSES="${2:?missing value for --n-classes}"; shift 2 ;;
    --device) DEVICE="${2:?missing value for --device}"; shift 2 ;;
    --resume) RESUME="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

for required in RUN_ID STAGE VARIANT PROTOCOL_ID FOLD SEED EPOCHS SPLIT_CSV FEATURE_DIR; do
  [[ -n "${!required}" ]] || { printf 'Missing required argument for %s\n' "$required" >&2; exit 2; }
done
[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { printf 'Invalid --run-id\n' >&2; exit 2; }
case "$STAGE" in smoke|proxy_a|proxy_replication) ;; *) printf 'Invalid --stage: %s\n' "$STAGE" >&2; exit 2 ;; esac
case "$VARIANT" in CE|LS|ENT|MARGIN|FULL|LS_ENT|LS_MARGIN|ENT_MARGIN|FOCAL) ;; *) printf 'Invalid --variant: %s\n' "$VARIANT" >&2; exit 2 ;; esac
[[ "$FOLD" =~ ^[0-4]$ ]] || { printf '%s\n' '--fold must be in [0,4]' >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { printf '%s\n' '--seed must be non-negative' >&2; exit 2; }
[[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || { printf '%s\n' '--epochs must be positive' >&2; exit 2; }
[[ "$N_CLASSES" =~ ^[2-9][0-9]*$ ]] || { printf '%s\n' '--n-classes must be at least 2' >&2; exit 2; }
if [[ "$VARIANT" == "CE" && -n "$BASELINE_METRICS" ]]; then
  printf 'CE must not receive --baseline-metrics\n' >&2; exit 2
fi
if [[ "$VARIANT" != "CE" && "$VARIANT" != "FOCAL" && -z "$BASELINE_METRICS" ]]; then
  printf 'Non-CE variants require --baseline-metrics\n' >&2; exit 2
fi

SPLIT_CSV="$(realpath -e -- "$SPLIT_CSV")"
FEATURE_DIR="$(realpath -e -- "$FEATURE_DIR")"
[[ -f "$SPLIT_CSV" && -d "$FEATURE_DIR" && -f "$TRAIN_ENTRYPOINT" ]] || { printf 'Required input is missing\n' >&2; exit 2; }
if [[ -n "$FEATURE_MANIFEST" ]]; then FEATURE_MANIFEST="$(realpath -e -- "$FEATURE_MANIFEST")"; fi
if [[ -n "$BASELINE_METRICS" ]]; then BASELINE_METRICS="$(realpath -e -- "$BASELINE_METRICS")"; fi

OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_ID}"
SOURCE_SPLIT_SHA256="$(sha256sum -- "$SPLIT_CSV" | cut -d' ' -f1)"
FEATURE_PATH_SHA256="$(printf '%s' "$FEATURE_DIR" | sha256sum | cut -d' ' -f1)"
STAGING_DIR="${OUTPUT_ROOT}/.staging/${SOURCE_SPLIT_SHA256}-${FEATURE_PATH_SHA256}"
REDACTED_SPLIT="${STAGING_DIR}/train_val.csv"
GENERATED_MANIFEST="${STAGING_DIR}/feature_manifest.json"

if [[ "$RESUME" == "false" ]]; then
  [[ ! -e "$OUTPUT_DIR" ]] || { printf 'Refusing existing output path: %s\n' "$OUTPUT_DIR" >&2; exit 2; }
  mkdir -p -- "$STAGING_DIR"
  python3 - "$SPLIT_CSV" "$REDACTED_SPLIT" <<'PY'
import sys
from pathlib import Path
import pandas as pd
source_path, output_path = map(Path, sys.argv[1:])
frame = pd.read_csv(source_path)
required = {"split", "slide_id", "label"}
missing = required.difference(frame.columns)
if missing:
    raise SystemExit(f"split CSV missing columns: {sorted(missing)}")
normalized = frame["split"].astype(str).str.strip().str.lower()
redacted = frame.loc[normalized.isin(["train", "val"])].copy()
redacted["split"] = normalized.loc[redacted.index]
if set(redacted["split"].unique()) != {"train", "val"}:
    raise SystemExit("source split must contain nonempty train and val rows")
redacted.to_csv(output_path, index=False)
PY
  if [[ -n "$FEATURE_MANIFEST" ]]; then
    if [[ -f "$GENERATED_MANIFEST" ]]; then
      cmp -s -- "$FEATURE_MANIFEST" "$GENERATED_MANIFEST" || { printf 'Staged feature manifest conflicts with supplied manifest\n' >&2; exit 2; }
    else
      cp -- "$FEATURE_MANIFEST" "$GENERATED_MANIFEST"
    fi
  elif [[ ! -f "$GENERATED_MANIFEST" ]]; then
    PYTHONPATH="${REPO_ROOT}/Meta_Ours${PYTHONPATH:+:${PYTHONPATH}}" /opt/anaconda3/envs/gmmamba/bin/python - "$FEATURE_DIR" "$REDACTED_SPLIT" "$GENERATED_MANIFEST" <<'PY'
import sys
from pathlib import Path
import pandas as pd
from train_candidate_e_fold import generate_feature_manifest
feature_dir, split_path, output_path = map(Path, sys.argv[1:])
frame = pd.read_csv(split_path)
stems = []
for _, row in frame.iterrows():
    value = row.get("path")
    stems.append(Path(str(value)).name.removesuffix(".h5") if value is not None and str(value).strip() not in {"", "nan"} else str(row["slide_id"]).removesuffix(".h5"))
generate_feature_manifest(feature_dir, output_path, stems)
PY
  fi
else
  [[ -f "${OUTPUT_DIR}/last.ckpt" && -f "$REDACTED_SPLIT" && -f "$GENERATED_MANIFEST" ]] || { printf 'Resume artifacts are incomplete\n' >&2; exit 2; }
fi

COMMAND=(
  /opt/anaconda3/envs/gmmamba/bin/python "$TRAIN_ENTRYPOINT"
  --run-id "$RUN_ID" --protocol-id "$PROTOCOL_ID" --stage "$STAGE" --variant "$VARIANT"
  --dataset "$DATASET" --fold "$FOLD" --seed "$SEED" --epochs "$EPOCHS"
  --n-classes "$N_CLASSES" --split-csv "$REDACTED_SPLIT"
  --source-split-sha256 "$SOURCE_SPLIT_SHA256" --feature-dir "$FEATURE_DIR"
  --feature-manifest "$GENERATED_MANIFEST" --output-dir "$OUTPUT_DIR"
)
[[ -n "$BASELINE_METRICS" ]] && COMMAND+=(--baseline-metrics "$BASELINE_METRICS")
[[ -n "$DEVICE" ]] && COMMAND+=(--device "$DEVICE")
[[ "$RESUME" == "true" ]] && COMMAND+=(--resume "${OUTPUT_DIR}/last.ckpt")

printf 'Launching Candidate E run %s (%s/%s)\n' "$RUN_ID" "$STAGE" "$VARIANT"
exec "${COMMAND[@]}"
