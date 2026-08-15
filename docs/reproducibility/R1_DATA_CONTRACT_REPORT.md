# R1 DATA-CONTRACT REPORT — TCGA-Lung canonical split, mapping, inner split, feature schema

- **Step:** R1 — executable fail-closed data-contract code (no model access)
- **Branch:** `repair/r1-data-contracts-20260815`
- **Base:** `eb778254ce6189297e6d394ef6a4cd2e60f77a3c` (R0 final, frozen)
- **Date (UTC):** 2026-08-15
- **Root manifest:** `provenance/r1_data_contract_manifest.json`

## 1. What R1 delivers

R1 converts the previously *audited* TCGA-Lung canonical split/patient/inner-split
invariants into *executable, fail-closed contracts* and removes a silent-role
fallback that could mask a data leak. It introduces:

| Artifact | Purpose |
|---|---|
| `contracts/data_contracts.py` | Offline, pure-Python contract engine (no torch/sklearn). |
| `scripts/validate_data_contracts.py` | Canonical-split CLI validator (39 PASS checks, exit 0). |
| `scripts/build_inner_train_manifest.py` | Deterministic inner 80/20 train/val builder from outer TRAIN only. |
| `splits/canonical/TCGA-Lung/patient_map.csv` | Deterministic slide→patient/label/cohort map (1,043 rows). |
| `splits/canonical/TCGA-Lung/SHA256SUMS` | Sorted deterministic digest file (6 entries). |
| `splits/development/TCGA-Lung/inner_train_v1.csv` | Future inner split (NOT_ACTIVE until R5 + retraining). |
| `provenance/feature_manifest.schema.json` | Feature-bag binding schema (locked 1536/fp32/int64). |
| `provenance/feature_binding_status.json` | Honest `UNBOUND_R1_NO_FEATURE_ACCESS`, blocks training. |
| `provenance/r1_data_contract_manifest.json` | R1 provenance manifest with hashes + verification commands. |
| `tests/test_data_contracts.py` | 37 tests (hermetic failure paths + read-only real registry). |

## 2. Retired contaminated inner split

`diagnostics/sensitivity_diagnostic_gate/inner_split_manifest.csv` was moved to
`archive/INVALID_inner_split_manifest_pre_R1.csv` (SHA256
`85ac62edba7efed2e23e60d940d168a65bbb58518585b3cf038129c3f23207b3`) because its
inner-validation populations were drawn from the *original outer TRAIN*:

| Fold | inner-val patients from TRAIN | contamination |
|---|---|---|
| 0 | 119/33 | 78.3% |
| 1 | 108/44 | 71.1% |
| 2 | 115/37 | 75.7% |
| 3 | 118/34 | 77.6% |
| 4 | 122/30 | 80.3% |

`INNER_SPLIT_SPEC.md` is rewritten with `INVALID / RETIRED — DO NOT USE FOR
SCIENTIFIC DECISIONS` status. The spec's "Outer-test/outer-train patient overlap:
946 (FAIL)" was a buggy *global-union* guard: it merged patient sets across folds,
which always overlaps by design (each patient is TEST once and TRAIN/VAL elsewhere).
The correct check is **per fold**, and R1 enforces it.

## 3. Silent role fallback removed

`diagnostics/sensitivity_diagnostic_gate/scripts/run_sensitivity_gate.py` had
`role.get((fold, patient), "TRAIN")` in two call sites, silently assigning any
unknown (fold, patient) to inner TRAIN — capable of masking a leak. Replaced with
`_strict_inner_role(role, fold, patient)` which raises `KeyError` on missing keys.
`main()` now also fails closed if the active inner-split manifest is absent (the
manifest is retired, so the gate will refuse to run until R5 re-supplies a valid
one). The historical bytes are preserved in git history; the executable is the
fail-closed version.

## 4. Canonical facts verified (locked)

- 1,043 unique slides; 946 unique patients; 5 folds × 1,043 rows = 5,215 rows.
- Schema exactly `slide_id,patient_id,split,label,cohort`; roles `train,val,test`.
- Cohort→label locked: `TCGA-LUAD→0`, `TCGA-LUSC→1`.
- Test-once semantics: every slide TEST exactly once; every patient TEST in exactly
  one fold (946 = 190+190+190+188+188).
- Per-fold counts locked in `provenance/r1_data_contract_manifest.json` and enforced
  by `contracts/data_contracts.py`.
- Obsolete `splits/TCGA-Lung` (647 slides) is explicitly rejected by the CLI.
- MD5 used only as a "bytes unchanged" check; SHA256 is the provenance standard.

## 5. Future inner split (NOT_ACTIVE)

`splits/development/TCGA-Lung/inner_train_v1.csv` (SHA256
`d12833d745a9c0933f47cd519d719f9b7b97f8c6672310c4623c677902bb5286`) built from
canonical `split == "train"` only, patient-level 80/20, seed `20260808 + outer_fold`.
Per-fold inner train/val patients: (455/113, 455/113, 455/113, 456/114, 456/114),
matching canonical TRAIN totals (568, 568, 568, 570, 570).
Metadata: `requires_retraining=true`, `compatible_with_existing_checkpoints=false`,
`scientific_use_status=NOT_ACTIVE_UNTIL_R5_AND_RETRAINING`.

## 6. Feature binding status

No feature bag was opened, hashed, or inspected in R1. The schema declares the
contract a future binding MUST satisfy; the status JSON states
`UNBOUND_R1_NO_FEATURE_ACCESS`, `real_feature_bags_inspected=false`,
`blocks_training=true`, `completion_step="R6 or an explicitly authorized
metadata-binding step"`. Training that depends on bound features remains blocked.

## 7. Verification

```
python scripts/verify_source_freeze.py --root .          # 27 checks (0 fail on clean worktree)
python scripts/validate_data_contracts.py --root splits/canonical/TCGA-Lung   # 39 PASS, exit 0
python -m pytest tests/test_source_freeze.py tests/test_data_contracts.py -q # 60 passed
```

Fold SHA256 values are byte-stable (fold_0..4 = `8f62597…`, `bb22cd5…`,
`0052b63…`, `18958b9…`, `f4205a5…`; patient_map = `21c3c3b…`).

## 8. Scope guard / honesty

- No model forward, training, inference, evaluation, or GPU work.
- No TEST sample features, predictions, or labels were accessed; only the committed
  split registry's static metadata (IDs/roles/labels/counts) was read.
- No canonical split CSV bytes were modified (MD5 unchanged vs locked values).
- No force push, no PR, no merge; work confined to `repair/r1-data-contracts-20260815`.
- Historical checkpoint-source identity remains `UNVERIFIED` (R0 standing limitation).

## Verdict

**R1 VERDICT: PASS — DATA/SPLIT CODE CONTRACTS**
**FEATURE BINDING: UNBOUND_R1_NO_FEATURE_ACCESS (blocks training until authorized binding)**
**HISTORICAL CHECKPOINT-SOURCE IDENTITY: UNVERIFIED** (standing R0 limitation, unchanged)