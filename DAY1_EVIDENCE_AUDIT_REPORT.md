# Day 1 Evidence Audit Report — pre-GRACE

Date: 2026-07-08
Purpose: freeze and audit current evidence before implementing GRACE-MIL.

---

## 1. Artifacts generated

This audit generated four CSV files in the project root:

- `DAY1_EVIDENCE_AUDIT.csv` — row-level metrics paths for selected current result artifacts.
- `DAY1_EVIDENCE_SUMMARY.csv` — aggregate summary for direct `results/GMMamba`, `results/Ours-GMMamba`, diagnosis, and baseline folders.
- `DAY1_CORE_DELTAS.csv` — fold-wise deltas for direct GMMamba vs Ours-GMMamba comparisons.
- `DAY1_PHASE_SUMMARY.csv` — phase-level summaries for P5 ESCA and P6 RCC.
- `DAY1_LUNG_PHASE_SUMMARY.csv` — phase-level summaries for P1/P2/P6 Lung runs.

---

## 2. Key audit finding: result families are not interchangeable

The repository contains multiple result families that answer different questions:

1. `results/GMMamba` and `results/Ours-GMMamba`
   - Direct baseline vs older Ours-GMMamba variants.
   - Contains `v_temp2_cga_ls_cls`, `cga_cls_only`, `er_cls_only`, etc.

2. `results/p1_baselines/TCGA-Lung`
   - HIER-MIL P1 5-fold Lung runs with baseline / AHGR / IER / HIER.
   - Includes calibration-oriented metrics in some logs/docs.

3. `results/p2_ablations/TCGA-Lung` and `results/p2_5fold/TCGA-Lung`
   - Ablation studies for entropy modes, no-warmup, random routing, attention-only, etc.

4. `results/p5_esca/TCGA-ESCA`
   - Later ESCA phase with baseline / IER / no-warmup.

5. `results/p6_rcc/TCGA-RCC`
   - RCC phase with baseline, IER, HIER, optimized HIER, P2/P3 variants, and multi-seed summaries.

6. `results/p6_lung/TCGA-Lung`
   - Later Lung P3 multi-seed and ensemble summaries.

These should not be merged into one table without labeling the exact protocol, method variant, feature setting, split, and evaluator.

---

## 3. Direct GMMamba vs Ours-GMMamba audit

### 3.1 TCGA-Lung direct comparison

Source:

- Baseline: `results/GMMamba/TCGA-Lung/fold_*/metrics.json`
- Ours: `results/Ours-GMMamba/TCGA-Lung/fold_*/v_temp2_cga_ls_cls/metrics.json`

Aggregate from metrics.json:

| Method | Folds | Accuracy | AUC | F1 |
|---|---:|---:|---:|---:|
| GMMamba_Lung | 5 | 92.11 ± 2.06 | 96.80 ± 1.15 | 93.62 ± 1.55 |
| Ours `v_temp2_cga_ls_cls` Lung | 5 | 91.82 ± 2.59 | 97.05 ± 0.50 | 93.42 ± 1.84 |

Fold-wise Ours - GMMamba deltas:

| Fold | ΔAccuracy | ΔAUC | ΔF1 |
|---:|---:|---:|---:|
| 0 | -1.54 pp | -2.41 pp | -1.22 pp |
| 1 | -6.15 pp | +0.25 pp | -4.28 pp |
| 2 | +0.78 pp | +0.68 pp | +0.65 pp |
| 3 | +3.88 pp | +1.63 pp | +2.87 pp |
| 4 | +1.55 pp | +1.09 pp | +0.95 pp |

Interpretation:

- Direct `v_temp2_cga_ls_cls` improves mean AUC by about +0.25 pp, but reduces mean accuracy by about -0.30 pp and F1 by about -0.20 pp.
- Fold 0 has a clear AUC drop.
- Fold 1 has a major accuracy/F1 drop despite AUC slightly improving.
- This supports the calibration/thresholding concern: ranking can improve while thresholded metrics degrade.

### 3.2 TCGA-ESCA direct comparison

Source:

- Baseline: `results/GMMamba/TCGA-ESCA/fold_*/metrics.json`
- Ours: `results/Ours-GMMamba/TCGA-ESCA/fold_*/v_temp2_cga_ls_cls/metrics.json`

Aggregate from metrics.json:

| Method | Folds | Accuracy | AUC | F1 |
|---|---:|---:|---:|---:|
| GMMamba_ESCA | 5 | 86.55 ± 5.51 | 94.17 ± 3.64 | 88.03 ± 4.76 |
| Ours `v_temp2_cga_ls_cls` ESCA | 5 | 94.23 ± 3.15 | 96.78 ± 2.48 | 94.84 ± 2.92 |

Fold-wise Ours - GMMamba deltas:

| Fold | ΔAccuracy | ΔAUC | ΔF1 |
|---:|---:|---:|---:|
| 0 | +3.23 pp | 0.00 pp | +2.86 pp |
| 1 | +9.38 pp | +3.57 pp | +9.02 pp |
| 2 | +12.90 pp | +0.84 pp | +9.91 pp |
| 3 | +6.45 pp | +5.13 pp | +6.06 pp |
| 4 | +6.45 pp | +3.51 pp | +6.21 pp |

Interpretation:

- This `TCGA-ESCA` folder shows strong Ours gains, but it does **not** match the previously reported ESCA headline table with GMMamba AUC 98.83 and Ours AUC 99.47.
- That headline appears to correspond to `TCGA-ESCA-152`, not this folder.

### 3.3 TCGA-ESCA-152 direct comparison

Source:

- Baseline: `results/GMMamba/TCGA-ESCA-152/fold_*/metrics.json`
- Ours: `results/Ours-GMMamba/TCGA-ESCA-152/fold_*/v_temp2_cga_ls_cls/metrics.json`

Aggregate from metrics.json:

| Method | Folds | Accuracy | AUC | F1 |
|---|---:|---:|---:|---:|
| GMMamba_ESCA152 | 5 | 93.38 ± 3.03 | 98.83 ± 1.09 | 94.13 ± 2.86 |
| Ours `v_temp2_cga_ls_cls` ESCA152 | 5 | 96.02 ± 2.50 | 99.47 ± 0.51 | 96.53 ± 2.24 |

Fold-wise Ours - GMMamba deltas:

| Fold | ΔAccuracy | ΔAUC | ΔF1 |
|---:|---:|---:|---:|
| 0 | +3.23 pp | 0.00 pp | +2.86 pp |
| 1 | ~0.00 pp | -0.43 pp | ~0.00 pp |
| 2 | +6.67 pp | +0.91 pp | +5.71 pp |
| 3 | +3.33 pp | +3.17 pp | +3.43 pp |
| 4 | 0.00 pp | -0.46 pp | 0.00 pp |

Interpretation:

- This is the source of the previously reported ESCA headline: Ours 99.47 ± 0.51 AUC vs GMMamba 98.83 ± 1.09 AUC.
- The gain is positive on mean AUC, but two folds are slightly negative in AUC.

---

## 4. RCC audit

Source:

- `results/p6_rcc/TCGA-RCC/*/metrics.json`
- `results/p6_rcc/TCGA-RCC/p3_ensemble_summary.json`

Important aggregate rows from `DAY1_PHASE_SUMMARY.csv`:

| Method | Folds | Accuracy | AUC | F1 |
|---|---:|---:|---:|---:|
| P6_RCC_baseline | 5 | 95.13 ± 1.51 | 98.09 ± 1.13 | 94.11 ± 1.17 |
| P6_RCC_ier | 5 | 94.91 ± 1.58 | 98.20 ± 0.86 | 93.77 ± 1.68 |
| P6_RCC_hier | 5 | 94.48 ± 2.37 | 97.97 ± 1.07 | 93.30 ± 2.66 |
| P6_RCC_hier_opt_p2 | 5 | 95.33 ± 3.27 | 98.26 ± 1.17 | 94.26 ± 3.58 |
| P6_RCC_p3_seed42 | 5 | 94.58 ± 1.84 | 98.31 ± 0.62 | 93.22 ± 1.91 |
| P6_RCC_p3_seed123 | 5 | 95.13 ± 2.00 | 98.06 ± 1.23 | 94.18 ± 2.22 |
| P6_RCC_p3_seed456 | 5 | 95.03 ± 1.14 | 97.66 ± 1.16 | 94.38 ± 0.90 |

Ensemble summary:

- `results/p6_rcc/TCGA-RCC/p3_ensemble_summary.json`
- Ensemble AUC: 98.84 ± 0.53
- Ensemble Accuracy: 95.13 ± 1.83
- Ensemble F1: 94.21 ± 2.08

Interpretation:

- The previously reported RCC headline appears to compare P6_RCC_baseline AUC 98.09 ± 1.13 against P3 ensemble AUC 98.84 ± 0.53.
- Single-seed P3 results do not uniformly dominate baseline; the strongest RCC headline currently depends on the P3 ensemble summary.
- For paper claims, the distinction between single-model, multi-seed, and ensemble must be explicit.

---

## 5. Lung phase audit

### 5.1 P1 Lung 5-fold

Source: `results/p1_baselines/TCGA-Lung/*/metrics.json`

| Method | Folds | Accuracy | AUC | F1 |
|---|---:|---:|---:|---:|
| P1_Lung_baseline | 5 | 90.72 ± 3.21 | 94.65 ± 1.53 | 92.42 ± 2.80 |
| P1_Lung_ahgr | 5 | 90.57 ± 3.42 | 93.98 ± 3.11 | 92.34 ± 2.70 |
| P1_Lung_ier | 5 | 92.27 ± 1.76 | 95.52 ± 1.75 | 93.66 ± 1.42 |
| P1_Lung_hier | 5 | 91.66 ± 1.78 | 96.12 ± 1.42 | 93.02 ± 1.66 |

Interpretation:

- In P1, HIER improves mean AUC over baseline (+1.47 pp), but IER has better Accuracy/F1 than HIER.
- AHGR-only is weaker than baseline in mean AUC.
- This supports the later concern: group-level AHGR alone is stable but not the main performance driver in this setting.

### 5.2 P2 Lung ablation summary

Source: `results/p2_ablations/TCGA-Lung/ablation_summary.txt`

Important fold-0 rows:

| Ablation | AUROC | AUPRC | Macro-F1 | ECE | Brier |
|---|---:|---:|---:|---:|---:|
| abl1_parabola | 0.9705 | 0.9699 | 0.9747 | 0.0308 | 0.0308 |
| abl2_nowarmup | 0.9842 | 0.9819 | 0.9686 | 0.0365 | 0.0326 |
| abl6_randomrouting | 0.9620 | 0.9574 | 0.9686 | 0.0414 | 0.0383 |
| abl7_attentiononly | 0.9829 | 0.9828 | 0.9610 | 0.0428 | 0.0405 |

Interpretation:

- On fold 0, some ablations have strong ranking and calibration metrics.
- Attention-only and no-warmup are strong, so any future GRACE claim must beat simple routing/attention controls.
- Random routing is non-trivial; random/reversed controls remain mandatory.

### 5.3 P6 Lung later phase

Source: `results/p6_lung/TCGA-Lung/*/metrics.json` and ensemble summary.

| Method | Folds | Accuracy | AUC | F1 |
|---|---:|---:|---:|---:|
| P6_Lung_baseline | 5 | 90.23 ± 1.53 | 94.74 ± 2.07 | 89.87 ± 2.00 |
| P6_Lung_p3_seed42 | 5 | 89.45 ± 2.18 | 93.57 ± 1.45 | 89.45 ± 2.50 |
| P6_Lung_p3_seed123 | 5 | 90.30 ± 2.37 | 93.57 ± 3.19 | 90.32 ± 2.69 |
| P6_Lung_p3_seed456 | 5 | 90.48 ± 1.98 | 92.75 ± 2.15 | 90.31 ± 2.37 |
| P6_Lung_p3_ensemble | 5 | 91.07 ± 2.22 | 95.29 ± 2.24 | 90.98 ± 2.61 |

Interpretation:

- Single-seed P3 variants are worse than P6 baseline in AUC.
- The ensemble improves over P6 baseline in AUC and accuracy, but the single-seed story is weak.
- If the user-reported Lung negative result refers to a single-seed P3 run, it is supported by this audit.
- If the user-reported Lung negative result refers to the ensemble, it is not supported by the audited ensemble summary.

---

## 6. Split and leakage sanity check

Inspected split schemas:

- `splits/TCGA-Lung/fold_0.csv`
  - columns: `slide_id,label,split,patient_id,path_old`
  - has explicit patient IDs.
- `splits/TCGA-ESCA/fold_0.csv`
  - columns: `slide_id,label,split,patient_id,path`
  - has explicit patient IDs.
- `Meta_Ours/w8yi_suite/common/splits/TCGA-Kidney/fold_0.csv`
  - columns: `slide_id,patient_id,cohort,label,split`
  - has explicit patient IDs.

Current audit did not find evidence of split leakage, but a full Day 1.5 check should programmatically verify all folds for patient overlap across train/val/test.

---

## 7. Main conclusions from Day 1

1. **The current headline result table is not one homogeneous protocol.**
   - ESCA headline comes from `TCGA-ESCA-152`.
   - RCC headline uses a P3 ensemble vs P6 baseline.
   - Lung has multiple conflicting result families: direct Ours-GMMamba, P1 HIER, P6 P3 single seeds, and P6 P3 ensemble.

2. **Lung is a calibration/stability problem, not a simple universal failure.**
   - Direct `v_temp2_cga_ls_cls` improves mean AUC slightly but reduces accuracy/F1.
   - P6 single-seed P3 variants are worse than baseline in AUC.
   - P6 ensemble recovers AUC.
   - This supports the GRACE framing: ranking, calibration, thresholding, and stability must be audited separately.

3. **IER appears stronger than AHGR-only on Lung P1.**
   - P1 IER has better Accuracy/F1 than P1 HIER.
   - AHGR-only underperforms baseline in mean AUC.
   - Therefore GRACE should not assume group routing helps automatically; it must prove group reliability is meaningful.

4. **RCC positive headline depends on ensemble.**
   - P6 baseline AUC: 98.09 ± 1.13.
   - P3 ensemble AUC: 98.84 ± 0.53.
   - Single-seed P3 variants are mixed.

5. **GRACE v1 should be evaluated primarily on calibration/stability plus non-inferior discrimination.**
   - Raw AUC alone is not enough and can be misleading.

---

## 8. Immediate next audit steps

Before implementing GRACE v1:

- [ ] Run patient-overlap checks for all folds in TCGA-Lung, TCGA-ESCA, TCGA-ESCA-152, and TCGA-Kidney/RCC splits.
- [ ] Recompute ECE/Brier/NLL for direct GMMamba/Ours predictions where probabilities exist.
- [ ] Decide which result family is the official pre-GRACE baseline for each dataset.
- [ ] Create a frozen `OFFICIAL_PRE_GRACE_RESULTS.md` table with exact path provenance.
- [ ] For Lung, identify whether the stress-test target should be direct `v_temp2_cga_ls_cls`, P1 HIER, or P6 P3 single-seed.

---

## 9. Recommended official pre-GRACE framing

For the next sprint, use this honest framing:

> Current evidence shows promising but inconsistent behavior. HIER-style entropy routing can improve AUC in some protocols, but Lung exhibits threshold/calibration instability and single-seed degradation. IER often drives performance more than AHGR. GRACE-MIL will therefore test whether group-level reliability learning can improve calibration/stability and preserve discrimination without noisy patch-level auxiliary CE.
