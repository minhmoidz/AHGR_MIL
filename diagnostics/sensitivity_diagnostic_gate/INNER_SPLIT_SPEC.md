# INNER_SPLIT_SPEC — patient-level TRAIN/VALIDATION split (Sensitivity Diagnostic Gate)

## Rule (fixed, preregistered, identical for all experiments)

1. **Population**: outer-train patients of each canonical outer fold f (split in {'train','val'}).
2. **Unit**: patient (patient_id). Slides inherit their patient's role.
3. **Stratification**: class label (patient-level, first slide label in that fold).
4. **Ratio**: 80% inner-train / 20% inner-validation (patient-level), per fold.
5. **Seed**: `20260808 + fold`, identical rule for all experiments.
6. **Tool**: `sklearn.model_selection.train_test_split` with `stratify=label`.

## Per-fold sizes

| outer_fold | outer_train_patients | inner_train | inner_validation | val_frac | seed | n_train_slides | n_val_slides |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 756 | 604 | 152 | 0.2011 | 20260808 | 571 | 257 |
| 1 | 756 | 604 | 152 | 0.2011 | 20260809 | 571 | 270 |
| 2 | 756 | 604 | 152 | 0.2011 | 20260810 | 576 | 256 |
| 3 | 758 | 606 | 152 | 0.2005 | 20260811 | 577 | 261 |
| 4 | 758 | 606 | 152 | 0.2005 | 20260812 | 577 | 256 |

## Guards

- Outer-test patients are never part of this manifest (verified below).
- (outer_fold, patient_id) unique. Inner roles are exactly {TRAIN, VALIDATION}.
- Outer-test/outer-train patient overlap: **946** (FAIL).
