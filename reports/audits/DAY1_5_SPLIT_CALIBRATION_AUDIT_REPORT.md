# Day 1.5 Split + Calibration Audit Report — pre-GRACE

Date: 2026-07-08
Purpose: verify split leakage status and recompute calibration/reliability metrics from prediction files before GRACE-MIL implementation.

---

## 1. Artifacts generated

- `DAY1_5_SPLIT_LEAKAGE_AUDIT.csv`
- `DAY1_5_CALIBRATION_AUDIT.csv`
- `DAY1_5_CALIBRATION_SUMMARY.csv`
- `DAY1_5_SPLIT_CALIBRATION_AUDIT_REPORT.md`

---

## 2. Split leakage audit

Programmatic split audit checked 37 split files from:

- `splits/TCGA-Lung/fold_*.csv`
- `splits/TCGA-ESCA/fold_*.csv`
- `splits/TCGA-ESCA-152/fold_*.csv`
- `Meta_Ours/w8yi_suite/common/splits/TCGA-Kidney/fold_*.csv`
- `Meta_Ours/w8yi_suite/common/splits/TCGA-KIRC/fold_*.csv`
- `Meta_Ours/w8yi_suite/common/splits/TCGA-KIRP/fold_*.csv`
- `Meta_Ours/w8yi_suite/common/splits/TCGA-KICH/fold_*.csv`

### Result

No patient-level overlap and no slide-level overlap were found between train/val/test splits in the checked files.

Status:

> **PASS — no split leakage detected in audited split CSVs.**

Caveat:

- This confirms split CSV integrity, not that every training command used the intended split file. Command provenance still needs to be frozen for official result rows.

---

## 3. Calibration audit method

Metrics were recomputed from `predictions.csv` files where available.

Recomputed metrics:

- Accuracy
- AUROC
- AUPRC
- F1 macro
- F1 binary-or-macro
- ECE with 10 bins
- Brier score
- NLL/log loss

Prediction schema handling:

- Binary files with `prob` were interpreted as positive-class probability.
- Files with `prob_0`, `prob_1`, ... were treated as full class probability vectors and normalized if necessary.
- For RCC multiclass, AUROC was recomputed as macro one-vs-rest AUROC.

---

## 4. Direct GMMamba vs Ours calibration audit

### 4.1 Direct TCGA-Lung

Source:

- `results/GMMamba/TCGA-Lung/fold_*/predictions.csv`
- `results/Ours-GMMamba/TCGA-Lung/fold_*/v_temp2_cga_ls_cls/predictions.csv`

| Method | Acc | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Lung GMMamba | 92.11 ± 2.06 | 96.80 ± 1.15 | 97.43 ± 1.58 | 91.64 ± 2.28 | 0.067 ± 0.025 | 0.068 ± 0.023 | 0.600 ± 0.308 |
| Direct Lung Ours `v_temp2_cga_ls_cls` | 91.82 ± 2.59 | 97.05 ± 0.50 | 98.25 ± 0.49 | 91.26 ± 3.01 | 0.050 ± 0.023 | 0.069 ± 0.019 | 0.264 ± 0.057 |

Interpretation:

- Ours has higher mean AUROC and AUPRC.
- Ours has lower mean Accuracy and Macro-F1.
- Ours improves ECE and NLL substantially.
- Brier is approximately tied/slightly worse for Ours.

This supports the GRACE framing:

> Current HIER/Ours improves ranking and some calibration indicators but has thresholded metric instability.

### 4.2 Direct TCGA-ESCA-152

| Method | Acc | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct ESCA152 Ours `v_temp2_cga_ls_cls` | 96.02 ± 2.50 | 99.47 ± 0.51 | 99.64 ± 0.35 | 95.92 ± 2.56 | 0.047 ± 0.027 | 0.033 ± 0.019 | 0.127 ± 0.066 |

Note:

- Direct ESCA152 GMMamba also exists in the calibration audit CSV, but the compact printout focused on Ours. Use `DAY1_5_CALIBRATION_SUMMARY.csv` for all rows.
- ESCA152 remains a positive dataset for Ours, but near-ceiling behavior means calibration/stability should be reported, not only AUROC.

---

## 5. P1 Lung calibration audit

Source:

- `results/p1_baselines/TCGA-Lung/*/predictions.csv`

| Method | Acc | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 Lung baseline | 90.72 ± 3.21 | 94.65 ± 1.53 | 95.30 ± 1.20 | 90.20 ± 3.30 | 0.092 ± 0.032 | 0.091 ± 0.031 | 1.489 ± 0.427 |
| P1 Lung IER | 92.27 ± 1.76 | 95.52 ± 1.75 | 95.77 ± 1.74 | 91.88 ± 1.88 | 0.077 ± 0.017 | 0.076 ± 0.017 | 1.444 ± 0.487 |
| P1 Lung HIER | 91.66 ± 1.78 | 96.12 ± 1.42 | 97.55 ± 1.01 | 91.31 ± 1.76 | 0.083 ± 0.019 | 0.081 ± 0.016 | 1.259 ± 0.410 |

Interpretation:

- HIER has best AUROC and AUPRC among these P1 rows.
- IER has better Accuracy, Macro-F1, ECE, and Brier than HIER.
- HIER improves NLL relative to baseline and IER, but NLL values are high overall due to overconfident probabilities.

Implication:

> IER appears to be the threshold/calibration driver in P1 Lung, while HIER improves ranking. GRACE should test whether group-level reliability can preserve HIER ranking while improving IER-like calibration/threshold behavior.

---

## 6. P6 Lung calibration audit

Source:

- `results/p6_lung/TCGA-Lung/*/predictions.csv`

| Method | Acc | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| P6 Lung baseline | 90.23 ± 1.53 | 95.09 ± 1.98 | 94.43 ± 2.09 | 90.17 ± 1.57 | 0.095 ± 0.015 | 0.094 ± 0.016 | 1.556 ± 0.592 |
| P6 Lung P3 seed42 | 89.45 ± 2.18 | 93.57 ± 1.45 | 91.20 ± 2.85 | 89.39 ± 2.19 | 0.080 ± 0.022 | 0.100 ± 0.020 | 0.398 ± 0.073 |

Interpretation:

- P3 seed42 is worse than baseline on Accuracy, AUROC, AUPRC, Macro-F1, and Brier.
- P3 seed42 improves ECE and NLL, suggesting less overconfidence but worse discrimination.
- This is exactly the kind of trade-off GRACE must resolve: calibration gain must not come at the cost of unacceptable discrimination loss.

Note:

- Recomputed AUROC from predictions can differ slightly from saved `metrics.json` values for some P6 rows. For calibration analysis, prediction-derived metrics are preferred because all metrics are recomputed from the same probability files.

---

## 7. P5 ESCA calibration audit

Source:

- `results/p5_esca/TCGA-ESCA/*/predictions.csv`

| Method | Acc | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| P5 ESCA baseline | 91.05 ± 4.68 | 94.82 ± 3.27 | 96.41 ± 2.91 | 90.92 ± 4.74 | 0.094 ± 0.048 | 0.090 ± 0.047 | 1.174 ± 0.752 |
| P5 ESCA nowarmup | 89.09 ± 6.00 | 94.45 ± 4.22 | 95.11 ± 5.19 | 88.86 ± 6.06 | 0.102 ± 0.056 | 0.097 ± 0.054 | 1.217 ± 0.757 |

Interpretation:

- In this P5 ESCA phase, no-warmup is worse than baseline on most metrics.
- This differs from ESCA152 direct headline results, confirming that ESCA result families must be separated.

---

## 8. P6 RCC calibration audit

Source:

- `results/p6_rcc/TCGA-RCC/*/predictions.csv`

| Method | Acc | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| P6 RCC baseline | 95.13 ± 1.51 | 98.14 ± 1.07 | 95.37 ± 2.48 | 94.11 ± 1.17 | 0.049 ± 0.015 | 0.096 ± 0.030 | 0.699 ± 0.211 |
| P6 RCC P3 seed42 | 94.58 ± 1.84 | 98.31 ± 0.62 | 96.69 ± 1.16 | 93.22 ± 1.91 | 0.025 ± 0.015 | 0.102 ± 0.036 | 0.240 ± 0.078 |

Interpretation:

- P3 seed42 improves AUROC, AUPRC, ECE, and NLL, but reduces Accuracy, Macro-F1, and Brier.
- Again, this supports calibration/ranking-vs-threshold trade-off rather than a simple performance-win story.

---

## 9. Main Day 1.5 conclusions

### C1. Split integrity is clean

No patient or slide leakage was detected in audited split CSVs.

### C2. Calibration metrics confirm the need for GRACE framing

Across key families, current HIER/P3-style methods often improve ranking and/or ECE/NLL but can degrade Accuracy, Macro-F1, or Brier.

This means the safest primary claim is not:

> We improve all classification metrics.

The safer claim is:

> We investigate and improve group-level reliability/calibration while preserving non-inferior discrimination.

### C3. Brier and ECE can disagree

Examples:

- Direct Lung Ours improves ECE and NLL but slightly worsens Brier.
- P6 RCC P3 seed42 improves ECE/NLL but worsens Brier and thresholded metrics.

Therefore GRACE must report multiple calibration metrics, not only ECE.

### C4. IER/Patch and HIER/Group roles differ

P1 Lung suggests:

- IER is better for thresholded metrics and Brier/ECE.
- HIER improves AUROC/AUPRC and NLL.

GRACE should aim to combine these strengths without noisy patch-level CE.

---

## 10. Updated official pre-GRACE result policy

Use three separate official evidence blocks:

### Block A — Direct Ours-GMMamba legacy comparison

Use for historical continuity:

- Direct Lung GMMamba vs `v_temp2_cga_ls_cls`
- Direct ESCA152 GMMamba vs `v_temp2_cga_ls_cls`

### Block B — P1/P2 Lung failure-mode block

Use for supervised-entropy double-bind and routing diagnostics:

- P1 baseline / IER / AHGR / HIER
- P2 random routing / attention-only / no-warmup / parabola

### Block C — P6 RCC/Lung/ESCA later phase block

Use for multi-seed/stability and GRACE target protocol:

- P6 RCC baseline vs P3/IER/HIER variants
- P6 Lung baseline vs P3 single-seed/ensemble variants
- P5 ESCA baseline vs IER/no-warmup

Do not combine these into one main paper table unless protocols are harmonized.

---

## 11. Next action before coding GRACE

Recommended next step:

> Create `OFFICIAL_PRE_GRACE_RESULTS.md` with a frozen table of the exact rows that will serve as the baseline/stress-test targets for GRACE v1.

Then begin implementation:

> GRACE v1: Group Disagreement Reliability Loss.

---

## 12. Readiness for GRACE implementation

Day 1.5 gate status:

- Split leakage check: PASS.
- Prediction-derived calibration audit: PASS.
- Evidence ambiguity identified: PASS.
- Need official pre-GRACE table: OPEN.

Recommendation:

> Proceed to freeze official pre-GRACE result rows, then implement GRACE v1.
