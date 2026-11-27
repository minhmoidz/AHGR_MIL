# ARTIFACT_CONTRACT (W3, post-review pass)

`cabv_cli.py` v3 (`schema_version: "cabv-3.0"`). Tested in `test_cabv_cli.py` (11 tests: valid/
invalid registry, target and predictions loading, two end-to-end subprocess smoke tests, one
argument-validation-failure smoke test).

## Two output objects, always kept separate

```json
{
  "schema_version": "cabv-3.0",
  "metadata_certificate": { ... },      // identifiability_certificate.certify() -- registry only
  "declared_target_source": "DEFAULT_DIAGNOSTIC_TARGET" | "USER_DECLARED",
  "declared_target_registry_support": { ... },   // present if --target given but no --predictions
  "prediction_evaluation": null | { ... }        // present only if --predictions given
}
```

`metadata_certificate` never reads a predictions file and never changes based on whether
`--predictions` was passed. `prediction_evaluation` is computed exclusively through
`bounds_engine.predictor_aware_accuracy_bounds` -- the same function used by
`build_tables.py` and `revision_v3/w2_predictor_bounds_recompute.py` -- so a CLI run cannot report
a different number than the tables/paper for the same inputs.

## CLI flags

| Flag | Required | Effect |
|---|---|---|
| `--csv --label-col --site-col --patient-col --sample-col --task --out` | yes | unchanged from v2: registry ingestion and metadata certificate |
| `--target` | no | domain_id,label,weight CSV; validated (`bounds_engine.validate_target`): rejects negative/NaN weights and weights not summing to 1. Default: `DEFAULT_DIAGNOSTIC_TARGET` (uniform over observed registry domains x labels), reported as such. |
| `--predictions` | no | patient_id,label,domain_id,correct CSV, one row per patient (duplicate patient_id rejected). Enables `prediction_evaluation`. |
| `--predictor-type` | required with `--predictions` | `SITE_ONLY` \| `CONSTANT` \| `GENERIC`; never inferred from the data. |
| `--default-label` | required for `SITE_ONLY`/`CONSTANT` | constant output (CONSTANT) or unseen-domain fallback (SITE_ONLY). |
| `--metadata-only` | no | documentation flag; the CLI never imports torch/features on any path regardless of this flag, since `prediction_evaluation` only ever reads a CSV of already-computed correctness, not raw features/predictions requiring a model forward pass. |

## Validated failure modes (plan's required negative-test list, status)

| Case | Status |
|---|---|
| Negative/NaN target weights | Rejected (`validate_target`), tested |
| Target weights not summing to 1 | Rejected, tested |
| Missing required registry/target/predictions columns | Rejected, tested |
| Duplicate predictions (same patient_id twice) | Rejected, tested |
| Accuracy outside [0,1] | Rejected (`validate_cell_accuracy`, exercised via `bounds_engine` tests; not yet a dedicated CLI-level test) |
| Reversed intervals / declared missing-cell interval | Rejected (`bounds_engine` tests) |
| Inconsistent predictor declaration (e.g. SITE_ONLY claim contradicted by data) | Rejected (`bounds_engine` test; not yet threaded through this CLI's `--predictions` path for SITE_ONLY -- see Open below) |
| Multislide patients, conflicting labels, patient leakage in train/val only, 2/3 classes, unseen target site, empty restricted target, unknown domains, row-order invariance, duplicate-slide invariance | **NOT yet tested at the CLI level** (`identifiability_certificate.certify` and `bounds_engine`'s own unit tests cover several of these at the function level, but no CLI-level integration test exercises them through `--csv`/`--predictions` end to end) |

## Open (honest, not closed this pass)

- `--metadata-only` is currently a no-op flag (documentation only); it does not change behavior
  because the current implementation never has a heavy-dependency code path to disable in the
  first place. If a future prediction-evaluation path needs torch/feature loading, this flag
  should gate it explicitly, with a test that `--metadata-only` actually fails fast rather than
  silently importing torch.
- The full plan W3 negative-test matrix (multislide patients, empty restricted target, etc.) is
  not yet run through the CLI end to end -- only through `bounds_engine`'s and
  `identifiability_certificate`'s own unit tests, which is a narrower guarantee (function-level,
  not integration-level).
- `train_named_mil.py`, `target_q_sensitivity.py` and `partial_identification.py` are NOT yet
  migrated to call this CLI or `bounds_engine` internally -- they remain as pre-revision,
  R02/R10-defective baselines kept for before/after diffing, not as live code paths. Migrating
  them is future work, not done this pass.
