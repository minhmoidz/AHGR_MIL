# INNER_SPLIT_SPEC — INVALID / RETIRED — DO NOT USE FOR SCIENTIFIC DECISIONS

> **STATUS: INVALID / RETIRED (R1, 2026-08-15)**
> This specification and the inner-validation split it describes are
> **contaminated** and **must not be used** for sensitivity, selection,
> thresholding, calibration, or any scientific claim.
> The active manifest was archived to:
> `diagnostics/sensitivity_diagnostic_gate/archive/INVALID_inner_split_manifest_pre_R1.csv`
> The active path `diagnostics/sensitivity_diagnostic_gate/inner_split_manifest.csv`
> **no longer exists**. Any current sensitivity code must fail closed until R5
> supplies a scientifically compatible inner split + checkpoint pair.

## Why it is invalid

The old rule defined its population as outer-train **patients** where
`split in {'train','val'}`. Independent audit (R1) found that the inner
VALIDATION patients of each outer fold were themselves part of the original
**model training** (canonical `split == "train"`), so inner-validation patients
were not independent of the trained checkpoints:

| Fold | Inner-val patients from original TRAIN | From original VAL | Contaminated fraction |
|---|---:|---:|---:|
| 0 | 119 | 33 | 78.3% |
| 1 | 108 | 44 | 71.1% |
| 2 | 115 | 37 | 75.7% |
| 3 | 118 | 34 | 77.6% |
| 4 | 122 | 30 | 80.3% |

## The false global-union guard (bug)

The spec's final guard read:

> Outer-test/outer-train patient overlap: **946** (FAIL)

That was a **global-union check bug**: it merged outer-train patients across
the five folds (a union), then compared against outer-test patients across all
folds. Outer-test patients appear in TEST of exactly one fold each, and every
patient is in TRAIN/VAL in the *other* folds, so a union-level comparison
always "fails". The correct leakage check is **per outer fold**: within each
fold, outer-test patients must be disjoint from that fold's inner population.
The 946 figure is not a leakage measure.

## Original (retired) rule — retained for historical evidence only

1. Population: outer-train patients of each canonical outer fold f (split in {'train','val'}).
2. Unit: patient. Slides inherit their patient's role.
3. Stratification: class label.
4. Ratio: 80% inner-train / 20% inner-validation, per fold.
5. Seed: `20260808 + fold`.
6. Tool: `sklearn.model_selection.train_test_split` with `stratify=label`.

## Replacement (future development, NOT active)

`scripts/build_inner_train_manifest.py` builds `splits/development/TCGA-Lung/`
from canonical `split == "train"` patients ONLY (80/20 inner, seed
`20260808 + outer_fold`, patient-level). That manifest is
`requires_retraining = true`, `compatible_with_existing_checkpoints = false`,
`scientific_use_status = NOT_ACTIVE_UNTIL_R5_AND_RETRAINING`. It is not pointed
to by any active sensitivity code during R1.