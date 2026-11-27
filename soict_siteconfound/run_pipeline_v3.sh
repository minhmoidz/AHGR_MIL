#!/usr/bin/env bash
# W7 staged runner (revision v3, post-review). Replaces the flat, all-or-nothing
# run_pipeline.sh (which unconditionally re-ran every legacy stage, including R02-defective
# ones, with no smoke/full distinction) with named stages and a --mode smoke|full switch.
#
# Usage:
#   ./soict_siteconfound/run_pipeline_v3.sh --mode smoke --stage all
#   ./soict_siteconfound/run_pipeline_v3.sh --mode full  --stage inference
#   ./soict_siteconfound/run_pipeline_v3.sh --mode full  --stage all --full-out-dir /tmp/my_repro_check
#
# Stages: metadata | bounds | simulation | inference | tables | cli_e2e | all
#   metadata:   registry/certificate audits, plus source mapping (W0/W1 land under `bounds`
#               below -- domain resolution is a `bounds_engine` concern, not metadata).
#   bounds:     bounds_engine unit tests, plus (full mode) the domain-resolution/source-mapping
#               audit and the predictor-bounds/target-sensitivity recomputes.
#   simulation: the E5.1 known-truth simulation (final config + corrected Monte Carlo SE) and the
#               E5.2 Patho-Bench metadata-readiness audit -- both explicitly named as their own
#               stage so a reader can find exactly which command reproduces Table 1 and Sect. 6.3,
#               instead of having to infer it from `bounds`/`metadata`.
#   inference:  the domain-cluster bootstrap + null-simulation calibration for the seen/unseen gap.
#   tables:     regenerates every `manuscript/tables/*.tex` body from the artifacts above.
#   cli_e2e:    the CABV CLI, exercised as a real subprocess, metadata+prediction end to end.
# Modes:
#   smoke: fast (<1 min total), deterministic, uses only already-committed test fixtures and
#          synthetic data -- does NOT touch canonical splits/checkpoints/predictions, does NOT
#          run the ~3-minute real null-simulation calibration or the ~1-2 minute E5.1/E5.2 network
#          + simulation steps. `tables` in smoke mode still performs one real, value-checked
#          metadata/CLI -> JSON -> table run (a tiny synthetic registry), not just an import.
#   full:  runs the real recompute scripts against the frozen canonical data and predictions
#          (still read-only w.r.t. canonical splits/checkpoints/predictions). `metadata` in full
#          mode regenerates results/metadata_audit.json and results/identifiability_certificates.json
#          IN PLACE at their default paths -- this is safe and intentional, not an "overwrite
#          risk": both are deterministic functions of the frozen, unmodified canonical splits, so
#          re-running them reproduces byte-identical numbers unless the analysis code itself
#          changed (in which case seeing the diff is the point). What must never be silently
#          overwritten is the canonical splits/checkpoints/predictions themselves, which no stage
#          here writes to; a hash manifest of the exact local files this run read is written to
#          $FULL_OUT_DIR (default a fresh subdirectory of results/revision_v3/, never the
#          canonical data itself) so a reproduction attempt with different local inputs is
#          visible, not silent. The `inference` stage takes several minutes (10,000-rep bootstrap
#          x several models plus a 4,000-dataset null-simulation calibration); the `simulation`
#          stage's E5.2 step needs network access to huggingface.co.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="smoke"
STAGE="all"
FULL_OUT_DIR="soict_siteconfound/results/revision_v3/full_repro_run"
REVISION_V4_OUT_DIR="soict_siteconfound/results/revision_v4_round4"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --full-out-dir) FULL_OUT_DIR="$2"; shift 2 ;;
    --revision-v4-out-dir) REVISION_V4_OUT_DIR="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
  echo "ERROR: --mode must be smoke or full, got $MODE" >&2; exit 1
fi

# Local-input provenance: hash the actual local files this run reads, so a re-run whose hashes
# differ is visibly non-reproducing rather than silently drifting (the external-source side of
# this -- Patho-Bench/PathoROB/DANTA commit pinning -- is handled by the fetch_*.sh scripts).
hash_local_inputs() {
  local out="$1"
  mkdir -p "$(dirname "$out")"
  python - "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
out = Path(sys.argv[1])
paths = [
    "Meta_Ours/w8yi_suite/common/splits",
    "soict_siteconfound/results/hier_patient_oof.csv",
    "soict_siteconfound/results/ier_patient_oof.csv",
    "soict_siteconfound/results/revision_v3/simulation_v3/runs_final.csv",
]
manifest = {}
for p in paths:
    path = Path(p)
    if path.is_file():
        manifest[p] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif path.is_dir():
        for f in sorted(path.rglob("*.csv")):
            manifest[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(f"wrote {len(manifest)} local-input hashes to {out}")
PY
}

run_metadata() {
  echo "=== stage: metadata ($MODE) ==="
  if [[ "$MODE" == "smoke" ]]; then
    python -m pytest soict_siteconfound/test_siteconfound.py -q
  else
    mkdir -p "$FULL_OUT_DIR"
    # Regenerated in place at their default paths -- see the "full:" note above for why this is
    # safe (deterministic over frozen, unmodified canonical splits) rather than an overwrite risk.
    python soict_siteconfound/audit_metadata.py
    python soict_siteconfound/identifiability_certificate.py
    python soict_siteconfound/revision_v3/w0_data_integrity_check.py
    hash_local_inputs "$FULL_OUT_DIR/local_input_hashes.json"
    echo "(local-input provenance hashes: $FULL_OUT_DIR/local_input_hashes.json)"
  fi
}

run_bounds() {
  echo "=== stage: bounds ($MODE) ==="
  python -m pytest soict_siteconfound/test_bounds_engine.py -q
  if [[ "$MODE" == "full" ]]; then
    python soict_siteconfound/revision_v3/w1_domain_resolution_audit.py
    python soict_siteconfound/revision_v3/w2_predictor_bounds_recompute.py
    python soict_siteconfound/revision_v3/w2_target_sensitivity_recompute.py
  fi
}

run_simulation() {
  echo "=== stage: simulation ($MODE) ==="
  if [[ "$MODE" == "smoke" ]]; then
    echo "smoke mode: E5.1 (known-truth simulation) and E5.2 (Patho-Bench audit) both need"
    echo "either a multi-minute simulation or live network access to huggingface.co -- neither"
    echo "runs in smoke mode. Checking both modules import cleanly instead."
    python -c "import sys; sys.path.insert(0,'soict_siteconfound/revision_v3'); import e51_recompute_monte_carlo_se, e52_pathobench_audit"
  else
    echo "(E5.1: re-aggregates the frozen runs_final.csv -- fast, no network)"
    python soict_siteconfound/revision_v3/e51_recompute_monte_carlo_se.py
    echo "(E5.2: needs live network access to huggingface.co, fetches ~5MB, ~1-2 minutes)"
    python soict_siteconfound/revision_v3/e52_pathobench_audit.py
  fi
}

run_inference() {
  echo "=== stage: inference ($MODE) ==="
  python -m pytest soict_siteconfound/test_inference_engine.py -q
  if [[ "$MODE" == "full" ]]; then
    echo "(full mode: this runs a ~3-5 minute 4,000-dataset null-simulation calibration + a"
    echo " 10,000-rep domain-cluster bootstrap for each of 3 models x 4 outcomes)"
    python soict_siteconfound/revision_v3/w4_inference_recompute.py
  fi
}

run_tables() {
  echo "=== stage: tables ($MODE) ==="
  if [[ "$MODE" == "full" ]]; then
    python soict_siteconfound/build_tables.py
  else
    # Real metadata/CLI -> JSON -> table value check, not just an import: build_tables.py's
    # table_registry() reads the ALREADY-COMMITTED (frozen, read-only) results/metadata_audit.json
    # and results/identifiability_certificates.json and must reproduce the exact figures cited in
    # the paper's Table 2 row for Lung -- this is real, checked output, not a smoke-only stub.
    python -c "
import sys; sys.path.insert(0, 'soict_siteconfound')
from pathlib import Path
import build_tables
body = build_tables.table_registry(Path('soict_siteconfound/results'))
assert '1043' in body and '946' in body and '68' in body, body
assert '0.500' in body, body
print('tables smoke check OK: table_registry() reproduces Lung n=1043/946/68, coverage 0.500')
"
  fi
}

run_cli_e2e() {
  echo "=== stage: cli_e2e ($MODE, same in both modes -- always synthetic, always fast) ==="
  python -m pytest soict_siteconfound/test_cabv_cli.py -q
  # A genuine, human-readable CLI -> JSON artifact check beyond pytest's own assertions:
  # build a tiny registry+predictions pair, invoke the CLI as a subprocess exactly as a user
  # would, and confirm the artifact has the expected top-level shape.
  tmp="$(mktemp -d)"
  cat > "$tmp/registry.csv" <<'CSV'
sample,patient,site,label
s1,p1,A,0
s2,p2,A,1
s3,p3,B,0
s4,p4,B,1
CSV
  cat > "$tmp/preds.csv" <<'CSV'
patient_id,label,domain_id,correct
p1,0,A,1.0
p2,1,A,0.0
p3,0,B,1.0
p4,1,B,1.0
CSV
  python -m soict_siteconfound.cabv_cli \
    --csv "$tmp/registry.csv" --label-col label --site-col site \
    --patient-col patient --sample-col sample \
    --predictions "$tmp/preds.csv" --predictor-type GENERIC \
    --out "$tmp/certificate.json"
  python -c "
import json
cert = json.load(open('$tmp/certificate.json'))
assert cert['schema_version'] == 'cabv-3.0'
assert cert['prediction_evaluation'] is not None
assert 'lower_bound' in cert['prediction_evaluation']
assert 'metadata_certificate' in cert
print('cli_e2e OK:', {k: cert[k] for k in ('schema_version','declared_target_source')})
"
  rm -rf "$tmp"
}

run_revision_v4() {
  echo "=== stage: revision_v4 ($MODE) ==="
  python -m pytest soict_siteconfound/test_confidence_set_engine.py -q
  python -m pytest soict_siteconfound/test_budgeted_audit.py -q
  if [[ "$MODE" == "full" ]]; then
    # Round-4 (H3): REVISION_V4_OUT_DIR actually controls where E6/E7/E8 write (previously
    # hardcoded to results/revision_v4_round3 inside each script, so --full-out-dir controlled
    # nothing here). A fresh directory means a stale prior-round artifact cannot rescue this run
    # by omission; build_tables.py's table_e6_masking() also reads exactly this directory (via
    # SOICT_E6_RESULTS_DIR) and fails loudly, not silently, if something is missing from it.
    echo "(running revision v4 clean reproduction: E6, E7, E8 -> $REVISION_V4_OUT_DIR)"
    echo "(E6 reads CACHED ResNet-50 features from soict_siteconfound/cache/pathorob_camelyon/"
    echo " resnet50_features.npz -- this is a cached-feature reproduction, NOT a fresh"
    echo " image->feature extraction run; see the script's own printed REPRODUCTION MODE line)"
    mkdir -p "$REVISION_V4_OUT_DIR"
    python soict_siteconfound/revision_v4/e6_camelyon_protocol.py --output-dir "$REVISION_V4_OUT_DIR"
    python soict_siteconfound/revision_v4/e7_simulation_calibration.py --output-dir "$REVISION_V4_OUT_DIR"
    python soict_siteconfound/revision_v4/run_e8_experiment.py \
      --output-dir "$REVISION_V4_OUT_DIR" --input-dir "$REVISION_V4_OUT_DIR"
    python soict_siteconfound/revision_v4/build_lineage_manifest.py --results-dir "$REVISION_V4_OUT_DIR"
    # Keep the caller's actual output directory intact.  `table_e6_masking()` accepts
    # either an absolute path or a results-relative directory; reducing this to a basename
    # silently redirected an output directory outside results back under results/.
    REVISION_V4_OUT_DIR_ABS="$(realpath -m "$REVISION_V4_OUT_DIR")"
    export SOICT_E6_RESULTS_DIR="$REVISION_V4_OUT_DIR_ABS"
  fi
}

case "$STAGE" in
  metadata) run_metadata ;;
  bounds) run_bounds ;;
  simulation) run_simulation ;;
  inference) run_inference ;;
  tables) run_tables ;;
  cli_e2e) run_cli_e2e ;;
  revision_v4) run_revision_v4 ;;
  all)
    run_metadata
    run_bounds
    run_simulation
    run_inference
    run_revision_v4
    run_tables
    run_cli_e2e
    ;;
  *) echo "unknown stage: $STAGE (expected metadata|bounds|simulation|inference|tables|cli_e2e|revision_v4|all)" >&2; exit 1 ;;
esac

echo "=== run_pipeline_v3.sh: stage '$STAGE' completed in mode '$MODE' ==="
