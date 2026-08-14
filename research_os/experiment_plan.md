# Experiment Plan

Status: DRAFT / NEXT ANALYSIS CYCLE  
Date: 2026-07-20  
Direction: protocol-aware reliability/selective-prediction analysis

## Objective

Run the minimum analyses needed to decide whether the current project can support a narrow reliability/selective-prediction paper direction.

## Protected files/directories

Do not delete or overwrite:

- `results/`
- `data/`
- `data_cache/`
- `splits/`
- `Meta_Ours/`
- `dsmil-wsi/`
- `research_os/results.tsv`
- `research_os/evidence_ledger.md`
- `reports/audits/`
- `reports/analyses/`

## Analysis A — Validation-only temperature scaling

Purpose:

- Convert current diagnostic-only temperature scaling into admissible validation-fitted calibration evidence.

Inputs needed:

- validation probabilities for each fold/method;
- test probabilities for each fold/method;
- method/protocol labels.

Gate:

- PASS if TCGA-ESCA Ours remains among the strongest calibrated methods after validation-fitted scaling.
- FAIL if proper validation-only scaling removes the ESCA calibration advantage or validation predictions cannot be recovered with provenance.

## Analysis B — Risk-coverage tables/curves

Coverage levels:

- 70%
- 80%
- 90%
- 95%
- AURC

Gate:

- PASS if TCGA-ESCA Ours shows favorable curve-level selective-risk behavior across most predeclared levels versus key baselines.
- FAIL if advantage only appears at cherry-picked coverage points.

## Analysis C — Protocol-family matrix

Families:

- Direct
- P1
- P5
- P6
- GRACE diagnostic

Gate:

- PASS if every comparison has clear protocol, split, fold, seed, method, prediction path, evaluator, and status.
- FAIL if protocol effects cannot be separated from model effects.

## Analysis D — Prior-art check

Focus topics:

- WSI MIL calibration;
- selective prediction / abstention;
- risk-coverage in pathology;
- entropy routing in MIL;
- group-level reliability/disagreement learning;
- protocol/evaluation audits in WSI MIL.

## Logging requirement

Any new generated analysis output must be registered in `experiments/registry/` or documented in `research_os/experiment_notes.md`, and the evidence chain must be updated if it is used for any claim.
