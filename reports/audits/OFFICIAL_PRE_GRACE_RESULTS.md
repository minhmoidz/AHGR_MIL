# Official Pre-GRACE Results

Date: 2026-07-08
Status: Frozen reference table before GRACE-MIL implementation

Purpose: define the exact pre-GRACE evidence rows that will be used as baseline, stress-test, and diagnostic references for GRACE v1.

---

## 1. Rule for using this file

Only results listed here should be treated as official pre-GRACE references in the next sprint.

Other results in `results/` may still be useful for debugging, but they must not be mixed into paper-style claims unless their protocol is explicitly added to this file.

All numbers below are derived from existing `metrics.json` and/or recomputed from `predictions.csv` during Day 1 and Day 1.5 audits.

Primary audit files:

- `DAY1_EVIDENCE_AUDIT_REPORT.md`
- `DAY1_EVIDENCE_AUDIT.csv`
- `DAY1_EVIDENCE_SUMMARY.csv`
- `DAY1_CORE_DELTAS.csv`
- `DAY1_PHASE_SUMMARY.csv`
- `DAY1_LUNG_PHASE_SUMMARY.csv`
- `DAY1_5_SPLIT_CALIBRATION_AUDIT_REPORT.md`
- `DAY1_5_SPLIT_LEAKAGE_AUDIT.csv`
- `DAY1_5_CALIBRATION_AUDIT.csv`
- `DAY1_5_CALIBRATION_SUMMARY.csv`

---

## 2. Split integrity status

Programmatic split audit checked 37 split files across:

- TCGA-Lung
- TCGA-ESCA
- TCGA-ESCA-152
- TCGA-Kidney / RCC-related KICH/KIRC/KIRP splits

Result:

> **PASS — no patient-level or slide-level leakage detected in audited split CSVs.**

Caveat:

- Split CSVs are clean, but each official result row still requires command/path provenance to confirm the intended split file was used.

---

## 3. Official evidence blocks

We freeze three evidence blocks.

### Block A — Legacy direct Ours-GMMamba comparison

Use this block for continuity with the current manuscript/reporting history.

Do **not** mix this block with P1/P5/P6 phase results in a single main table unless explicitly labeled.

### Block B — Lung failure-mode and calibration block

Use this block to motivate GRACE: patch/group entropy routing currently improves some ranking/calibration metrics but creates threshold/stability trade-offs.

### Block C — Later phase RCC/ESCA/Lung stability block

Use this block to define stress-test targets for GRACE v1.

---

## 4. Block A — Legacy direct Ours-GMMamba comparison

### 4.1 TCGA-Lung direct legacy comparison

Paths:

- Baseline: `results/GMMamba/TCGA-Lung/fold_*/metrics.json`
- Baseline predictions: `results/GMMamba/TCGA-Lung/fold_*/predictions.csv`
- Ours: `results/Ours-GMMamba/TCGA-Lung/fold_*/v_temp2_cga_ls_cls/metrics.json`
- Ours predictions: `results/Ours-GMMamba/TCGA-Lung/fold_*/v_temp2_cga_ls_cls/predictions.csv`

| Method | Folds | Accuracy | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GMMamba | 5 | 92.11 ± 2.06 | 96.80 ± 1.15 | 97.43 ± 1.58 | 91.64 ± 2.28 | 0.067 ± 0.025 | 0.068 ± 0.023 | 0.600 ± 0.308 |
| Ours `v_temp2_cga_ls_cls` | 5 | 91.82 ± 2.59 | 97.05 ± 0.50 | 98.25 ± 0.49 | 91.26 ± 3.01 | 0.050 ± 0.023 | 0.069 ± 0.019 | 0.264 ± 0.057 |

Official interpretation:

- Ours improves AUROC, AUPRC, ECE, and NLL.
- Ours slightly worsens Accuracy, Macro-F1, and Brier.
- This is a ranking/calibration-vs-threshold trade-off, not a universal win.

GRACE target on this block:

- Preserve or improve Ours AUROC/AUPRC.
- Recover thresholded metrics toward baseline.
- Improve or maintain ECE and Brier jointly.

---

### 4.2 TCGA-ESCA-152 direct legacy comparison

Paths:

- Baseline: `results/GMMamba/TCGA-ESCA-152/fold_*/metrics.json`
- Ours: `results/Ours-GMMamba/TCGA-ESCA-152/fold_*/v_temp2_cga_ls_cls/metrics.json`

| Method | Folds | Accuracy | AUROC | F1 |
|---|---:|---:|---:|---:|
| GMMamba ESCA152 | 5 | 93.38 ± 3.03 | 98.83 ± 1.09 | 94.13 ± 2.86 |
| Ours `v_temp2_cga_ls_cls` ESCA152 | 5 | 96.02 ± 2.50 | 99.47 ± 0.51 | 96.53 ± 2.24 |

Additional recomputed Ours calibration metrics:

| Method | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Ours `v_temp2_cga_ls_cls` ESCA152 | 99.47 ± 0.51 | 99.64 ± 0.35 | 95.92 ± 2.56 | 0.047 ± 0.027 | 0.033 ± 0.019 | 0.127 ± 0.066 |

Official interpretation:

- ESCA152 is a positive legacy result for Ours.
- However, ESCA152 is near-ceiling; do not overclaim based only on this dataset.

GRACE target on this block:

- Maintain near-ceiling AUROC.
- Avoid degradation in ECE/Brier.
- Do not tune specifically to ESCA152.

---

## 5. Block B — P1 Lung failure-mode block

Paths:

- `results/p1_baselines/TCGA-Lung/baseline*/metrics.json`
- `results/p1_baselines/TCGA-Lung/ier*/metrics.json`
- `results/p1_baselines/TCGA-Lung/ahgr*/metrics.json`
- `results/p1_baselines/TCGA-Lung/hier*/metrics.json`
- corresponding `predictions.csv` files

| Method | Folds | Accuracy | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 Lung baseline | 5 | 90.72 ± 3.21 | 94.65 ± 1.53 | 95.30 ± 1.20 | 90.20 ± 3.30 | 0.092 ± 0.032 | 0.091 ± 0.031 | 1.489 ± 0.427 |
| P1 Lung AHGR | 5 | 90.57 ± 3.42 | 93.98 ± 3.11 | TODO_FROM_CSV | TODO_FROM_CSV | TODO_FROM_CSV | TODO_FROM_CSV | TODO_FROM_CSV |
| P1 Lung IER | 5 | 92.27 ± 1.76 | 95.52 ± 1.75 | 95.77 ± 1.74 | 91.88 ± 1.88 | 0.077 ± 0.017 | 0.076 ± 0.017 | 1.444 ± 0.487 |
| P1 Lung HIER | 5 | 91.66 ± 1.78 | 96.12 ± 1.42 | 97.55 ± 1.01 | 91.31 ± 1.76 | 0.083 ± 0.019 | 0.081 ± 0.016 | 1.259 ± 0.410 |

Official interpretation:

- HIER improves AUROC/AUPRC over baseline and IER.
- IER is stronger than HIER on Accuracy, Macro-F1, ECE, and Brier.
- AHGR-only is not a strong standalone method in this block.
- This motivates GRACE: recover HIER ranking while achieving IER-like calibration/threshold stability.

GRACE target on this block:

- Beat or match P1 HIER on AUROC/AUPRC.
- Beat or match P1 IER on ECE/Brier and thresholded metrics.
- Demonstrate learned group reliability is better than random/reversed routing.

---

## 6. Block B2 — P2 Lung routing ablation controls

Path:

- `results/p2_ablations/TCGA-Lung/ablation_summary.txt`

Fold-0 control rows:

| Ablation | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ |
|---|---:|---:|---:|---:|---:|
| `abl1_parabola` | 0.9705 | 0.9699 | 0.9747 | 0.0308 | 0.0308 |
| `abl2_nowarmup` | 0.9842 | 0.9819 | 0.9686 | 0.0365 | 0.0326 |
| `abl6_randomrouting` | 0.9620 | 0.9574 | 0.9686 | 0.0414 | 0.0383 |
| `abl7_attentiononly` | 0.9829 | 0.9828 | 0.9610 | 0.0428 | 0.0405 |

Official interpretation:

- Attention-only is very competitive on fold 0.
- Random routing is not a trivial failure.
- GRACE must include random and reversed uncertainty controls.

GRACE target on this block:

- GRACE v1 must outperform random routing.
- GRACE v1 should match or beat attention-only on at least one of AUROC/AUPRC and at least one calibration metric.

---

## 7. Block C — P6 RCC stability block

Paths:

- Baseline: `results/p6_rcc/TCGA-RCC/baseline_fold*/metrics.json`
- P3 seed42: `results/p6_rcc/TCGA-RCC/p3_seed42_fold*/metrics.json`
- Ensemble: `results/p6_rcc/TCGA-RCC/p3_ensemble_summary.json`

| Method | Folds | Accuracy | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P6 RCC baseline | 5 | 95.13 ± 1.51 | 98.14 ± 1.07 | 95.37 ± 2.48 | 94.11 ± 1.17 | 0.049 ± 0.015 | 0.096 ± 0.030 | 0.699 ± 0.211 |
| P6 RCC P3 seed42 | 5 | 94.58 ± 1.84 | 98.31 ± 0.62 | 96.69 ± 1.16 | 93.22 ± 1.91 | 0.025 ± 0.015 | 0.102 ± 0.036 | 0.240 ± 0.078 |
| P6 RCC P3 ensemble | 5 | 95.13 ± 1.83 | 98.84 ± 0.53 | TODO_FROM_ENSEMBLE_OR_RECOMPUTE | 94.21 ± 2.08 | TODO | TODO | TODO |

Official interpretation:

- P3 seed42 improves AUROC/AUPRC/ECE/NLL but worsens Accuracy/Macro-F1/Brier.
- P3 ensemble provides the strongest RCC headline AUROC.
- Single-seed and ensemble claims must be separated.

GRACE target on this block:

- Single-model GRACE should improve or match P3 seed42 calibration without worsening Brier.
- If using ensemble, explicitly label it as ensemble.

---

## 8. Block C2 — P6 Lung stress-test block

Paths:

- Baseline: `results/p6_lung/TCGA-Lung/baseline_fold*/metrics.json`
- P3 seed42: `results/p6_lung/TCGA-Lung/hier_p3_seed42_fold*/metrics.json`
- Ensemble: `results/p6_lung/TCGA-Lung/hier_p3_ensemble_summary.json`

| Method | Folds | Accuracy | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P6 Lung baseline | 5 | 90.23 ± 1.53 | 95.09 ± 1.98 | 94.43 ± 2.09 | 90.17 ± 1.57 | 0.095 ± 0.015 | 0.094 ± 0.016 | 1.556 ± 0.592 |
| P6 Lung P3 seed42 | 5 | 89.45 ± 2.18 | 93.57 ± 1.45 | 91.20 ± 2.85 | 89.39 ± 2.19 | 0.080 ± 0.022 | 0.100 ± 0.020 | 0.398 ± 0.073 |
| P6 Lung P3 ensemble | 5 | 91.07 ± 2.22 | 95.29 ± 2.24 | TODO_FROM_ENSEMBLE_OR_RECOMPUTE | 90.98 ± 2.61 | TODO | TODO | TODO |

Official interpretation:

- P3 seed42 is the clearest single-seed Lung stress-test failure: it improves ECE/NLL but loses discrimination and Brier.
- P3 ensemble recovers AUROC and accuracy but is not directly comparable to single-model baselines unless labeled as ensemble.

GRACE target on this block:

- On Lung, GRACE must be non-inferior to baseline AUROC within -0.5 pp.
- GRACE must not worsen Brier.
- GRACE should improve ECE/NLL without sacrificing AUPRC or Macro-F1.

---

## 9. Block C3 — P5 ESCA later phase

Paths:

- Baseline: `results/p5_esca/TCGA-ESCA/baseline_fold*/metrics.json`
- No-warmup: `results/p5_esca/TCGA-ESCA/abl2_nowarmup_fold*/metrics.json`
- IER: `results/p5_esca/TCGA-ESCA/ier_fold*/metrics.json`

| Method | Folds | Accuracy | AUROC | AUPRC | Macro-F1 | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P5 ESCA baseline | 5 | 91.05 ± 4.68 | 94.82 ± 3.27 | 96.41 ± 2.91 | 90.92 ± 4.74 | 0.094 ± 0.048 | 0.090 ± 0.047 | 1.174 ± 0.752 |
| P5 ESCA nowarmup | 5 | 89.09 ± 6.00 | 94.45 ± 4.22 | 95.11 ± 5.19 | 88.86 ± 6.06 | 0.102 ± 0.056 | 0.097 ± 0.054 | 1.217 ± 0.757 |

Official interpretation:

- In this P5 ESCA phase, no-warmup is weaker than baseline.
- Do not use P5 ESCA as evidence for no-warmup benefit.
- Use P5 ESCA as a small-data robustness check.

---

## 10. Official GRACE v1 pass/fail thresholds

### Required pass on Lung stress-test

GRACE v1 must satisfy all:

- AUROC no worse than P6 Lung baseline by more than 0.5 pp.
- Brier no worse than P6 Lung baseline.
- ECE or NLL improved over P6 Lung baseline.
- Macro-F1 not worse by more than 0.5 pp unless AUROC/AUPRC and calibration gains are very strong.

### Required pass on RCC

GRACE v1 should satisfy at least two:

- AUROC ≥ P6 RCC baseline.
- AUPRC ≥ P6 RCC baseline.
- ECE < P6 RCC baseline.
- NLL < P6 RCC baseline.
- Brier ≤ P6 RCC baseline.

### Required pass on ESCA/ESCA152

GRACE v1 should not degrade near-ceiling ESCA152:

- AUROC drop ≤ 0.5 pp.
- Brier and ECE not worse than legacy Ours or baseline, depending on chosen protocol.

### Required routing-control pass

GRACE v1 must beat or meaningfully differ from:

- random routing;
- reversed uncertainty routing;
- attention-only routing.

If GRACE performs similarly to random/reversed routing, the reliability head is not meaningful.

---

## 11. Official paper-safe wording before GRACE

Allowed statement:

> Pre-GRACE evidence shows that HIER-style entropy routing can improve ranking and some calibration metrics, but thresholded performance and Brier score are inconsistent across protocols. IER often improves threshold behavior, while HIER improves ranking. This motivates GRACE-MIL, which will test whether group-level reliability learning can preserve ranking gains while improving calibration/stability without noisy patch-level auxiliary supervision.

Forbidden statement:

> HIER-MIL consistently outperforms GMMamba across datasets.

---

## 12. Next implementation target

Proceed to:

> **GRACE v1 — Group Disagreement Reliability Loss.**

Implementation should preserve all old flags/configs so every pre-GRACE row above remains reproducible.
