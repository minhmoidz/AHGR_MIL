# Candidate E Target Result Contract

contract_id: TRC-CAL-E-001  
date: 2026-07-26  
status: **APPROVED_FOR_IMPLEMENTATION_AND_SMOKE_PROXY_ONLY**  
hypothesis_id: HYP-CAL-E-001  
paper use: prohibited until confirmatory adequacy and evidence freeze

## 1. Purpose

Pre-register a bounded, validation-only falsification program for a finite-sample calibration-oriented WSI MIL objective. This contract is not retroactive and does not validate the legacy Candidate E campaign.

## 2. Scientific boundary

Candidate E v2 is not claimed to be a novel calibration loss. It is a controlled factorial transfer test of established regularization ideas in the current WSI MIL protocol.

The factors are:

1. label smoothing;
2. normalized entropy anti-saturation;
3. maximum-softmax confidence-margin penalty.

The maximum-confidence margin is exploratory. It must not be described as a principled calibration constraint or novelty contribution without additional evidence.

## 3. Formal hypothesis

Compared with matched true CE, at least one pre-registered factorial cell may reduce held-out validation NLL and Brier while AUROC and AUPRC remain within fixed noninferiority margins. The signal must replicate on an independent validation fold and must not be explained fully by a simpler factor or validation-only temperature scaling.

## 4. Datasets and release order

### Proxy-A

- Dataset: TCGA-ESCA.
- Fold: 0.
- Seed: 42.
- Epoch budget: 15.
- Splits used: train and validation only.
- Test access: prohibited.

### Independent replication

- Dataset: TCGA-ESCA.
- Fold: 1.
- Seed: 43.
- Epoch budget: 15.
- Arms: true CE and one deterministically selected proxy variant only.
- Test access: prohibited.

### Conditional confirmatory phase

Only after `PROXY_PASS` and separate user budget approval:

- fresh TCGA-ESCA folds 0–4;
- seed policy `42 + fold`;
- 50 epochs per fold;
- true CE and selected Candidate E arm;
- test exactly once only after all checkpoints/configs are frozen and `test_authorized=true` is recorded.

TCGA-Lung is conditional replication after ESCA main PASS. RCC Sample is excluded from confirmatory evidence.

## 5. Loss contract


definitions:

```text
CE:      epsilon=0.00, lambda_ent=0.00, lambda_margin=0.00
LS:      epsilon=0.05, lambda_ent=0.00, lambda_margin=0.00
ENT:     epsilon=0.00, lambda_ent=0.10, lambda_margin=0.00
MARGIN:  epsilon=0.00, lambda_ent=0.00, lambda_margin=1.00, tau=0.95
FULL:    epsilon=0.05, lambda_ent=0.10, lambda_margin=1.00, tau=0.95
```

Provisional constants require user approval through this contract. They are engineering priors inherited from the remediation proposal, not optimized values.

If minimum Proxy-A passes the early integrity/ranking screen, complete the remaining factorial cells on the same fold:

```text
LS+ENT
LS+MARGIN
ENT+MARGIN
```

No coefficient or threshold changes are allowed after Proxy-A begins. A changed coefficient is a new hypothesis and requires a new TRC.

## 6. Matched training contract

All compared arms must share:

- model architecture and initialization policy;
- feature directory and feature provenance;
- split file and patient grouping;
- optimizer, scheduler, learning rate, weight decay;
- augmentation and sampling/class-weight policy;
- epoch budget;
- checkpoint-selection rule;
- evaluator and metric implementation;
- output schema and provenance requirements.

Candidate E may not receive a larger search budget than CE without explicit multiplicity handling.

## 7. Checkpoint selection

Recommended rule, pending code-readiness validation:

1. identify validation epochs satisfying provisional discrimination feasibility:
   - AUROC no more than 0.01 below the matched CE validation reference;
   - AUPRC no more than 0.01 below the matched CE validation reference;
2. among feasible epochs, select the lowest validation NLL;
3. break ties by lower Brier, then higher AUROC, then earlier epoch;
4. if no feasible epoch exists, the arm fails the proxy.

The matched CE reference must be produced first on the same fold/code version. The rule cannot be changed after Candidate arms begin.

## 8. Temperature-scaling control

Mandatory comparisons:

1. raw CE;
2. CE + validation-only temperature scaling;
3. raw Candidate E;
4. Candidate E + validation-only temperature scaling.

For validation proxy assessment, temperature fitting and scoring must be separated by predeclared cross-fitting within validation predictions. A temperature may not be fit and evaluated on the same samples.

For confirmatory folds, temperature is fit only on the fold validation set and evaluated on the frozen test set.

## 9. Metrics

### Primary

- NLL, lower is better.
- Brier score, lower is better.

### Hard safety/noninferiority

- AUROC.
- AUPRC.

### Supportive

- Accuracy.
- Macro-F1.
- ECE10 top-label and classwise calibration.
- AURC.
- Risk at 70%, 80%, 90%, 95% coverage.
- High-confidence errors at thresholds 0.90 and 0.95.
- Logit norm, max-confidence distribution and margin activation rate.

ECE cannot rescue a failure on NLL/Brier or discrimination.

## 10. Proxy-A provisional gate

A Candidate cell passes Proxy-A only if, relative to matched raw CE:

- NLL relative reduction is at least 5%;
- Brier relative reduction is at least 3%;
- AUROC delta is at least -0.01;
- AUPRC delta is at least -0.01;
- ECE does not worsen by more than 0.01 absolute;
- no provenance, checkpoint, schema or test-access failure occurs;
- the raw candidate is not worse than CE+cross-fitted TS by at least 5% on both NLL and Brier.

Selection priority:

1. pass hard ranking gates;
2. lower NLL;
3. lower Brier;
4. fewer factors if practically equivalent;
5. ECE as support/tiebreak only.

## 11. Immediate proxy kill conditions

- any test split access;
- NaN/Inf or checkpoint corruption;
- AUROC or AUPRC delta below -0.02;
- both NLL and Brier worse than CE;
- malformed rows must be dropped to compute metrics;
- config/threshold/metric/fold/seed needs changing after viewing results;
- no true-CE baseline on the same code path;
- temperature is evaluated on the same samples used for fitting.

Gray-zone results are `INCONCLUSIVE/HOLD`, not PASS.

## 12. Independent replication gate

The selected Candidate variant passes ESCA fold-1 replication only if:

- NLL and Brier both improve in the same direction;
- each primary metric improves by at least 2% relative;
- AUROC and AUPRC deltas are each at least -0.01;
- pooled fold-0/fold-1 validation predictions show at least 5% NLL and 3% Brier reduction with discrimination deltas at least -0.01;
- the config is unchanged from the deterministic Proxy-A selection.

`PROXY_PASS` requires both Proxy-A and independent replication PASS.

If replication fails, no third rescue fold, seed, threshold or coefficient is permitted under this TRC.

## 13. Conditional full ESCA gate

The future full ESCA phase, if separately approved, passes only if:

- all 10 fresh runs complete: CE + selected variant over five folds;
- test is accessed once per frozen checkpoint;
- OOF test coverage is exactly 156 rows per arm;
- pooled NLL relative reduction is at least 5%;
- pooled Brier relative reduction is at least 3%;
- NLL improves on at least 4/5 folds;
- Brier improves on at least 3/5 folds;
- patient-level, fold-stratified paired bootstrap is run with 10,000 replicates;
- at least one primary metric has a 95% CI entirely in the improvement direction;
- the other primary has observed improvement and an upper CI no worse than +0.01 NLL or +0.005 Brier;
- one-sided 95% lower confidence bounds for AUROC and AUPRC differences are above -0.01;
- raw Candidate E is not jointly dominated by CE+validation-only TS on NLL and Brier.

A failed ESCA gate blocks Lung and full factorial expansion.

## 14. Budget

### Initial program ceiling

- Smoke: 1 run.
- Proxy-A minimum variants: 5 runs.
- Optional completion of Proxy-A 2³ factorial: up to 3 runs.
- Independent replication: 2 runs.
- Conditional fresh ESCA main: 10 runs.
- Initial maximum: 21 runs.

### Conditional Q1 extensions

Require separate approval after ESCA main PASS:

- remaining fresh ESCA factorial cells across five folds: up to 30 additional runs;
- Lung CE versus selected variant: 10 additional runs;
- total program ceiling: 61 runs.

Approved current compute boundary:

- implementation and non-compute tests: authorized;
- smoke plus proxy only: maximum 11 runs;
- fresh full ESCA, factorial extension, Lung, and test inference: not authorized and require a new explicit approval after `PROXY_PASS`;
- GPU-hour/wall-clock consumption should be recorded for every run; no background full campaign may be launched.

## 15. Protected files

- `splits/TCGA-ESCA/fold_0.csv` through `fold_4.csv`;
- `splits/TCGA-Lung/fold_0.csv` through `fold_4.csv`;
- feature directories and their manifests;
- `reports/analyses/candidate_a/` and `reports/analyses/candidate_a_manifest.yaml`;
- `archive/candidate_e_legacy_20260726/`;
- this approved TRC and experiment matrix;
- evaluator implementation/hash after `CODE_READINESS_PASS`;
- backbone/model-creation code outside the approved Candidate E implementation scope.

Changing a protected split or evaluator invalidates affected evidence and requires a new experiment ID/version.

## 16. Required provenance per run

- immutable run and attempt IDs;
- full root and `Meta_Ours` commit hashes;
- resolved config and config hash;
- split and feature-manifest hashes;
- exact command and environment;
- atomic best/last checkpoints with all three model components, optimizer/scheduler and RNG states;
- validation predictions with canonical `logit_k`/`prob_k` columns;
- test-access audit event for confirmatory runs;
- manifest, checksums and explicit status.

## 17. Allowed and forbidden interpretation

### Allowed after proxy

- only `PROXY_PASS`, `PROXY_KILL`, `PROXY_FAIL`, `PROXY_NAN` or `INCONCLUSIVE` as experiment-governance outcomes;
- proxy metrics are diagnostic and cannot enter a paper.

### Forbidden before confirmatory adequacy

- novel loss;
- first calibration-aware WSI MIL objective;
- SOTA;
- clinical trust/safety/readiness;
- generalization across cancers;
- Candidate E improves WSI MIL;
- any positive claim from the legacy campaign.

## 18. Approval checklist

- [x] Legacy Candidate E archived/quarantined.
- [x] Candidate A evidence state reconciled and protected.
- [x] HYP-CAL-E-001 registered.
- [x] Dialectical validation score 7.4 with revised bounded framing.
- [x] Prior-art risk assessed as High; component novelty rejected.
- [x] User approves loss constants: epsilon 0.05, lambda_ent 0.10, lambda_margin 1.0, tau 0.95.
- [x] User approves proxy thresholds and hard-kill rules.
- [x] User approves the feasibility-constrained NLL checkpoint rule.
- [x] User approves smoke plus proxy ceiling: maximum 11 runs.
- [x] Full ESCA/Lung/test compute remains explicitly unapproved pending `PROXY_PASS`.
- [x] Code-readiness strategy approved.
- [ ] `CODE_READINESS_PASS` completed.
- [ ] `SMOKE_PASS` completed before proxy.

This contract authorizes implementation, readiness verification, one smoke run, and the registered validation-only proxy program. It does not authorize full 5-fold or test inference.
