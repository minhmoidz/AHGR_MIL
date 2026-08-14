# Selective Prediction / Reliability Analysis Report

Date: 2026-07-20  
Status: research analysis artifact, not paper prose

## Scope

This analysis scans curated existing `predictions.csv` files and computes a consistent metric suite for Q1 direction assessment.

Generated artifacts:

- `official_prediction_inventory.tsv`
- `selective_prediction_summary.tsv`
- `risk_coverage_summary.tsv`
- `high_confidence_wrong_summary.tsv`
- `calibration_after_abstention.tsv`
- `selective_prediction_aggregate.tsv`
- `selective_prediction_analysis.py`

Rows processed:

```text
inventory_rows=185
summary_rows=185
risk_rows=555
```

## Primary finding

The strongest remaining Q1 direction is not a positive GRACE method paper. The most defensible direction is a protocol-aware reliability/selective-prediction paper built around pre-GRACE Ours-GMMamba evidence, especially TCGA-ESCA and TCGA-ESCA-152, with TCGA-Lung treated honestly as mixed and with GRACE as negative diagnostic evidence.

## Direct TCGA-Lung block

| Method | AUROC | AUPRC | Accuracy | Macro-F1 | ECE10 ↓ | Brier ↓ | NLL ↓ | MSP AURC ↓ | Risk@90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ACMIL | 0.978443 | 0.985767 | 0.924234 | 0.919947 | 0.047838 | 0.117027 | 0.236620 | 0.014037 | 0.035897 |
| MambaMIL | 0.977724 | 0.986291 | 0.925784 | 0.922038 | 0.056654 | 0.126691 | 0.316817 | 0.013649 | 0.047863 |
| DSMIL | 0.972926 | 0.981076 | 0.913476 | 0.908702 | 0.041573 | 0.125829 | 0.217302 | 0.018574 | 0.052991 |
| TransMIL | 0.972656 | 0.981762 | 0.919642 | 0.914193 | 0.073670 | 0.150907 | 0.586434 | 0.022590 | 0.051282 |
| Ours-v_temp2_cga_ls_cls | 0.970494 | 0.982497 | 0.918151 | 0.912584 | 0.049745 | 0.138096 | 0.264331 | 0.037179 | 0.058120 |
| GMMamba | 0.967999 | 0.974340 | 0.921133 | 0.916359 | 0.067308 | 0.135596 | 0.593200 | 0.025071 | 0.042735 |
| IBMIL | 0.943894 | 0.964195 | 0.884103 | 0.876884 | 0.101392 | 0.205792 | 0.360789 | 0.042847 | 0.094017 |

Interpretation:

- Ours improves AUROC, AUPRC, ECE10, and NLL versus GMMamba.
- Ours worsens Accuracy, Macro-F1, Brier, MSP AURC, and Risk@90 versus GMMamba.
- Ours is not the best direct Lung method; ACMIL/MambaMIL/DSMIL are stronger on several headline and selective metrics.
- Lung cannot support a broad SOTA or broad selective-prediction win claim for Ours.

## Direct TCGA-ESCA block

| Method | AUROC | AUPRC | Accuracy | Macro-F1 | ECE10 ↓ | Brier ↓ | NLL ↓ | MSP AURC ↓ | Risk@90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ours-v_temp2_cga_ls_cls | 0.967818 | 0.969157 | 0.942339 | 0.941336 | 0.036733 | 0.101693 | 0.194251 | 0.022807 | 0.035468 |
| TransMIL | 0.962499 | 0.963744 | 0.916734 | 0.914731 | 0.070882 | 0.137199 | 0.398678 | 0.036182 | 0.049507 |
| MambaMIL | 0.957584 | 0.964595 | 0.923185 | 0.920927 | 0.073052 | 0.142559 | 0.528252 | 0.062297 | 0.056650 |
| DSMIL | 0.956575 | 0.968800 | 0.890726 | 0.882396 | 0.104343 | 0.171401 | 0.297836 | 0.040480 | 0.085222 |
| ACMIL | 0.955604 | 0.971393 | 0.890726 | 0.879234 | 0.086327 | 0.166128 | 0.277598 | 0.039324 | 0.092365 |
| GMMamba | 0.941720 | 0.949481 | 0.865524 | 0.862679 | 0.120810 | 0.232856 | 0.987166 | 0.044214 | 0.099015 |
| IBMIL | 0.926471 | 0.953720 | 0.865121 | 0.856737 | 0.189056 | 0.290221 | 0.481258 | 0.070177 | 0.113793 |

Interpretation:

- TCGA-ESCA is the strongest direct evidence block for Ours.
- Ours is best on AUROC, Accuracy, Macro-F1, ECE10, Brier, NLL, MSP AURC, and Risk@90 among the listed direct methods.
- ACMIL has higher AUPRC than Ours in this block, so AUPRC claim must be metric-specific and honest.

## Direct TCGA-ESCA-152 block

| Method | AUROC | AUPRC | Accuracy | Macro-F1 | ECE10 ↓ | Brier ↓ | NLL ↓ | MSP AURC ↓ | Risk@90 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ours-v_temp2_cga_ls_cls | 0.994679 | 0.996380 | 0.960215 | 0.959158 | 0.047270 | 0.065044 | 0.126592 | 0.006096 | 0.014550 |
| DSMIL | 0.993766 | 0.995795 | 0.940645 | 0.938995 | 0.110344 | 0.105189 | 0.193281 | 0.005498 | 0.029365 |
| ACMIL | 0.983790 | 0.990058 | 0.920645 | 0.915251 | 0.064142 | 0.097248 | 0.160582 | 0.014429 | 0.037037 |
| IBMIL | 0.966390 | 0.964558 | 0.907312 | 0.900771 | 0.207151 | 0.214774 | 0.367228 | 0.036385 | 0.066667 |

Interpretation:

- Ours is strongest on most metrics in ESCA-152.
- DSMIL has slightly lower MSP AURC, so selective prediction is not universally best for Ours.
- ESCA-152 is near-ceiling and should be support evidence, not the sole Q1 claim.

## P1/P6/GRACE diagnostic findings

### P1 Lung

- P1-HIER has strongest AUROC/AUPRC in the P1 block.
- P1-IER has stronger Accuracy/Macro-F1/ECE/Brier/MSP AURC than HIER.
- This supports the ranking-vs-threshold/calibration trade-off story.

### P6 Lung

- P6 baseline beats P6 P3 seed42 on AUROC/AUPRC/Accuracy/Macro-F1/Brier/MSP AURC.
- P6 P3 seed42 improves ECE/NLL but harms ranking and selective metrics.
- This is a strong warning against claiming calibration gains without ranking/selective-risk checks.

### P6 RCC

- P6 P3 seed42 improves AUROC/AUPRC/ECE/NLL/MSP AURC versus baseline.
- It worsens Accuracy/Macro-F1/Brier and high-confidence wrong rate.
- Single-seed and ensemble claims must stay separate.

### GRACE

- GRACE diagnostic rows reproduce the failure pattern: threshold/calibration-like gains can coexist with AUROC/AUPRC/NLL failures.
- GRACE should not be used as positive method evidence.
- GRACE is useful as negative/failure-mode evidence.

## Q1 direction assessment

### Best supported direction

PIVOT_ANALYSIS + NARROW_CLAIM:

> A protocol-aware reliability and selective-prediction paper built around pre-GRACE Ours-GMMamba/HIER evidence, with GRACE as negative diagnostic evidence.

### Strongest positive evidence

- TCGA-ESCA direct block: Ours has the best overall reliability/selective profile among listed direct methods except AUPRC, where ACMIL is slightly higher.
- TCGA-ESCA-152: Ours is near-ceiling and strong on most metrics, but near-ceiling status weakens it as sole evidence.
- Lung: Ours improves AUROC/AUPRC/ECE/NLL versus GMMamba, but loses selective prediction and is not strongest against ACMIL/MambaMIL/DSMIL.

### Weaknesses for Q1

- Ours is not the best direct Lung method on headline or selective metrics.
- Selective prediction advantage is not universal; Lung MSP AURC/Risk@90 are worse than GMMamba.
- Calibration claims must be compared against validation-only temperature scaling before becoming paper claims.
- Prior-art threats are high for generic Mamba/group-MIL novelty.

## Recommended next actions

1. Stop GRACE method expansion.
2. Create a new Research OS direction file for protocol-aware reliability/selective prediction.
3. Add validation-only temperature scaling baselines for GMMamba/Ours and key baselines.
4. Create risk-coverage plots for Direct ESCA, ESCA-152, and Lung.
5. Decide whether the Q1 claim is:
   - ESCA-focused narrow reliability/selective-prediction claim, or
   - broader benchmark/protocol-audit claim.

## Forbidden claims after this analysis

- Do not claim GRACE improves WSI MIL.
- Do not claim Ours is SOTA across datasets.
- Do not claim Ours improves selective prediction on Lung.
- Do not claim universal calibration improvement without temperature-scaling comparison.
- Do not mix Direct/P1/P5/P6/GRACE result families in a single headline table without protocol labels.
