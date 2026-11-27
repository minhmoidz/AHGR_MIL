#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python soict_siteconfound/audit_metadata.py
python soict_siteconfound/validate_protocol.py
python soict_siteconfound/identifiability_certificate.py
python soict_siteconfound/validate_synthetic_support.py
python soict_siteconfound/simulate_protocol_bias.py
python soict_siteconfound/extract_mean_features.py
python soict_siteconfound/probe_site_features.py --permutations "${SITE_PERMUTATIONS:-100}"
python soict_siteconfound/analyze_oof_predictions.py
python soict_siteconfound/analyze_oof_clustered.py
python soict_siteconfound/partial_identification.py
python soict_siteconfound/inference_supplement.py
python soict_siteconfound/evaluate_site_subspace.py
python soict_siteconfound/stress_test_metadata.py
python soict_siteconfound/make_figures.py
python soict_siteconfound/build_tables.py
pytest -q soict_siteconfound/test_siteconfound.py
