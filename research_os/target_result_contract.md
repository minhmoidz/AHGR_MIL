# Target Result Contract

Status: DRAFT — not yet approved for confirmatory claims  
Date: 2026-07-20  
Direction: protocol-aware reliability/selective-prediction analysis

## Purpose

Define the evidence required before this project can make any positive reliability/selective-prediction claim.

This TRC is for analysis planning only until explicitly approved. It does not retroactively validate past results.

## Target claim family

Potential claim family, pending evidence:

```text
Protocol-separated WSI MIL evaluation reveals dataset- and metric-dependent reliability/selective-prediction behavior; pre-GRACE Ours-GMMamba evidence is strongest on TCGA-ESCA, while Lung and GRACE diagnostics expose failure modes and trade-offs.
```

## Datasets/protocol blocks

Required blocks:

1. Direct TCGA-ESCA.
2. Direct TCGA-ESCA-152.
3. Direct TCGA-Lung.
4. P1/P6 HIER/IER/AHGR blocks as diagnostic protocol evidence.
5. GRACE diagnostic rows as negative evidence only.

## Required baselines/methods

For direct protocol blocks, include available prediction-level rows for:

- Ours-v_temp2_cga_ls_cls.
- GMMamba.
- ACMIL.
- MambaMIL.
- DSMIL.
- TransMIL.
- IBMIL where available.

## Required analyses

### A1 — Validation-only temperature scaling

- Fit temperature on validation predictions only, per fold.
- Evaluate on held-out test predictions.
- Report ECE10, Brier, NLL before/after scaling.
- AUROC/AUPRC should remain unchanged by scaling and should be checked.

Pass condition:

- TCGA-ESCA Ours remains among the strongest methods on calibrated metrics after validation-fitted scaling.
- Any calibration advantage is not explained entirely by missing validation protocol.

Fail condition:

- Proper validation-only scaling removes the ESCA calibration/reliability advantage.
- Validation predictions cannot be recovered or regenerated with acceptable provenance.

### A2 — Risk-coverage analysis

Use predeclared coverage levels:

- 70%
- 80%
- 90%
- 95%
- AURC

Pass condition:

- TCGA-ESCA Ours has favorable risk-coverage behavior across most predeclared levels versus key baselines.
- ESCA-152 supports but does not solely drive the conclusion.
- Lung is reported as mixed/stress-test evidence, not hidden.

Fail condition:

- Ours only wins at cherry-picked coverage points.
- A key baseline dominates Ours on ESCA curve-level selective risk.

### A3 — Protocol-family matrix

Required fields:

- protocol family
- dataset
- fold/seed
- method/variant
- split file
- prediction path
- evaluator/source
- status: positive, mixed, negative, diagnostic-only, invalid

Pass condition:

- Every comparison used in a claim has a clear protocol label and provenance.

Fail condition:

- Protocol effects cannot be separated from model effects.

### A4 — Prior-art check

Required topics:

- WSI MIL calibration
- selective prediction / abstention
- risk-coverage in computational pathology
- entropy routing in MIL
- group-level reliability/disagreement learning
- protocol/evaluation audits in WSI MIL

Pass condition:

- No close prior work makes the same contribution with stronger evidence under similar settings, or the difference is clearly documented.

Fail condition:

- A close prior work already covers the same analysis/contribution with comparable or stronger evidence.

## Explicitly forbidden claims under this TRC

- GRACE improves WSI MIL.
- Learned reliability routing improves WSI MIL.
- HIER-MIL consistently outperforms GMMamba across datasets.
- Ours is SOTA across datasets.
- Ours improves selective prediction on Lung.
- Universal calibration improvement.
- Novelty/first claims before prior-art check.

## Approval status

- **Current status:** DRAFT.
- **Can support paper prose?** No.
- **Next action:** run or recover validation-only temperature scaling inputs, then generate risk-coverage tables/figures under this TRC.
