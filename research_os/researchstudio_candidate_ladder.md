# ResearchStudio Q1 Candidate Ladder

Date: 2026-07-21  
Status: ACTIVE RESEARCH-PLANNING ARTIFACT  
Scope: read-only ideation and prior-art scouting; not paper prose  
Selected starting direction: Candidate A

## 1. Decision

Start with Candidate A:

> **Protocol-aware selective reliability for WSI MIL**

Candidate A will be evaluated against predeclared gates before any move to a later candidate. If Candidate A fails, do not weaken its gate or force a positive story. Record the failure and move to the next candidate in the ladder.

Sequential candidate ladder:

1. **Candidate A — Protocol-aware selective reliability for WSI MIL**
2. **Candidate B — Bounded post-hoc reliability layer for WSI MIL**
3. **Candidate C — Routing-free group-disagreement reliability score**
4. **Candidate D — Foundation-feature reliability stress test**
5. **Candidate E — Calibration-constrained MIL training objective** — deferred; reconsider only after separate hypothesis, prior-art, proxy, compute, and TRC approval

GRACE learned routing, GRACE-Reg/no-routing, and uniform identity-control remain negative or diagnostic evidence. This ladder does not authorize GRACE method expansion.

## 2. Global constraints

- Do not modify `Meta_Ours/` or `dsmil-wsi/` during Candidate A.
- Do not run training during the initial Candidate A cycle.
- Do not modify evaluator code, split files, or labels.
- Do not use `results/clean/` as an official baseline.
- Do not mix Direct, P1, P5, P6, and GRACE rows without explicit protocol labels.
- Do not claim novelty, SOTA, broad superiority, universal calibration improvement, or performance not traceable to `research_os/results.tsv`.
- Treat all ResearchStudio outputs as hypotheses, planning notes, or TODOs until Research OS gates pass.
- Do not lower a candidate's pass/fail gate after seeing its results.

## 3. Candidate A — Protocol-aware selective reliability for WSI MIL

### 3.1 Problem / bottleneck

Current WSI MIL evidence may support different reliability conclusions depending on dataset, split protocol, calibration procedure, metric, and retained coverage. Comparisons that mix protocol families can confound model effects with evaluation effects.

### 3.2 Proposed mechanism

Build a protocol-separated reliability and selective-prediction evaluation framework using existing prediction artifacts first:

- separate Direct, P1, P5, P6, and GRACE-diagnostic families;
- preserve dataset, fold, seed, split, evaluator, method, and prediction-path provenance;
- evaluate discrimination, calibration, and selective prediction separately;
- fit temperature scaling on validation predictions only, per fold;
- evaluate calibrated models only on held-out test predictions;
- report selective risk at 70%, 80%, 90%, and 95% coverage;
- report AURC or an explicitly defined equivalent curve summary;
- use GRACE runs only for negative diagnostic and failure-mode analysis.

### 3.3 Why this is not another MIL architecture

The direction does not add another aggregation or routing block. Its contribution candidate is a protocol-aware reliability mechanism and evaluation contract for WSI MIL, with strict provenance and no-cherry-picking gates.

### 3.4 Required datasets and protocol blocks

Minimum required blocks:

- Direct TCGA-ESCA;
- Direct TCGA-ESCA-152;
- Direct TCGA-Lung;
- P1/P5/P6 rows where prediction provenance is complete;
- GRACE rows as diagnostic-only evidence.

### 3.5 Required baselines

Use only baselines with available, provenance-clear prediction artifacts:

- pre-GRACE Ours-GMMamba/HIER (`Ours-v_temp2_cga_ls_cls`);
- GMMamba;
- MambaMIL;
- ACMIL;
- DSMIL;
- TransMIL;
- IBMIL where available.

A missing baseline must be marked as unavailable or `TODO_RESULT_NEEDED`; no result may be estimated.

### 3.6 Metrics

Primary discrimination metrics:

- AUROC;
- AUPRC;
- Accuracy;
- Macro-F1.

Calibration and selective-prediction metrics:

- ECE10;
- Brier score;
- NLL;
- risk at 70%, 80%, 90%, and 95% coverage;
- AURC;
- before/after validation-only temperature scaling where admissible.

### 3.7 Candidate A pass gate

Candidate A may continue only if all applicable conditions hold:

1. Protocol provenance is complete enough to distinguish protocol effects from model effects.
2. Validation-only temperature scaling can be performed with valid validation/test separation and provenance.
3. TCGA-ESCA Ours remains among the stronger methods on calibrated reliability metrics after validation-fitted scaling.
4. TCGA-ESCA shows favorable selective-risk behavior against key baselines across most predeclared coverage levels, not only a chosen threshold.
5. ESCA-152 may support the conclusion but cannot be its sole basis.
6. TCGA-Lung is reported as mixed/stress-test evidence and is not hidden or reframed as a broad win.
7. Prior-art scouting does not find a Critical collision without a documented differentiation strategy.

### 3.8 Candidate A fail gate

Candidate A fails if any decisive condition occurs:

- proper validation-only scaling removes the apparent ESCA reliability advantage;
- validation predictions cannot be recovered or regenerated with acceptable provenance;
- a key baseline dominates Ours on ESCA curve-level selective risk;
- favorable behavior appears only at cherry-picked coverage points;
- protocol effects cannot be separated from model effects;
- closest prior work already covers the same contribution with comparable or stronger evidence and no defensible distinction remains;
- evidence is insufficient for a Q1-facing contribution after result-adequacy review.

If Candidate A fails:

1. retain and log the negative result;
2. do not lower the gate;
3. update the hypothesis status and decision record;
4. move to Candidate B.

### 3.9 Candidate A initial analysis order

Read-only / prediction-level work must precede new training:

1. Inventory validation and test predictions with provenance.
2. Build the protocol-family matrix.
3. Run validation-only temperature scaling.
4. Run risk-coverage analysis at the predeclared coverage levels and compute AURC.
5. Compare against simple confidence, entropy, and margin selectors where inputs permit.
6. Complete focused prior-art checking for WSI MIL calibration, abstention, selective prediction, risk-coverage, and protocol audits.
7. Evaluate Candidate A against its pass/fail gate.

## 4. Candidate B — Bounded post-hoc reliability layer

### Trigger

Enter Candidate B only if Candidate A fails as a standalone protocol-aware reliability direction, or if Candidate A passes analysis gates but requires a more explicit method mechanism.

### Mechanism

Compare post-hoc reliability mechanisms that do not retrain the MIL model:

- validation-only temperature scaling;
- maximum confidence;
- predictive entropy;
- top-class margin;
- conservative post-hoc confidence-score normalization or replacement baselines supported by verified prior art;
- abstention based on validation-selected thresholds.

### Minimum gate

Candidate B must outperform or provide a reproducible advantage over simple confidence/entropy/margin baselines on ESCA selective risk without changing AUROC/AUPRC ordering or relying on a cherry-picked threshold.

### Prior-art risk

High. Temperature scaling, post-hoc confidence estimation, and selective classification are established. Candidate B cannot rely on applying these methods to WSI MIL alone as a novelty claim.

## 5. Candidate C — Routing-free group-disagreement reliability

### Trigger

Enter Candidate C if Candidate B does not provide a sufficiently differentiated or useful mechanism, and only if group-level outputs can be obtained without uncontrolled method-code changes.

### Mechanism

Use group disagreement, entropy, or variance only as a post-hoc reliability score. Do not route features or alter bag predictions.

### Minimum gate

The group score must improve selective-risk ranking over confidence, entropy, and margin baselines across more than one admissible fold/protocol block while preserving discrimination metrics.

### Prior-art requirement

`TODO_EVIDENCE_NEEDED: verify disagreement-based uncertainty and group-reliability prior art specific to MIL and computational pathology.`

## 6. Candidate D — Foundation-feature reliability stress test

### Trigger

Enter Candidate D only after an artifact inventory confirms that multiple feature backbones have comparable predictions, splits, and provenance, or after a separately approved compute plan.

### Mechanism

Separate representation effects from MIL-head effects by comparing calibration and selective risk across feature backbones under fixed protocols.

### Minimum gate

At least two meaningful feature families and multiple MIL heads must be comparable without protocol contamination, and a reliability pattern must survive beyond one dataset/fold.

### Prior-art requirement

`TODO_EVIDENCE_NEEDED: verify pathology foundation-model papers that report calibration, uncertainty, abstention, or risk-coverage rather than discrimination alone.`

## 7. Candidate E — Calibration-constrained MIL training objective

### Status

**DEFERRED / NOT AUTHORIZED BY THIS ARTIFACT**

Candidate E is more method-like but has the highest compute and code risk and may repeat the GRACE failure pattern. It may be considered only after:

- a new falsifiable hypothesis is registered and dialectically approved;
- prior-art collision risk is assessed;
- Candidate A–C evidence motivates the objective;
- a new Target Result Contract is approved;
- a cheap proxy protocol is approved;
- protected files and compute budget are defined.

No training objective or method-code change is authorized now.

## 8. Conservative prior-art anchors

The following sources establish nearby prior art and must be considered during later literature-matrix and scoop-check work. They are source pointers only, not manuscript citations or BibTeX entries.

1. Guo et al., **On Calibration of Modern Neural Networks** (2017).  
   Source: https://arxiv.org/abs/1706.04599  
   Relevance: temperature scaling and post-hoc calibration are established baselines.

2. Stacke et al., **A Closer Look at Domain Shift for Deep Learning in Histopathology** (2019).  
   Source: https://arxiv.org/abs/1909.11575  
   Relevance: histopathology/WSI domain shift and data-preparation sensitivity are established concerns.

3. Koh et al., **WILDS: A Benchmark of in-the-Wild Distribution Shifts** (2020/2021).  
   Source: https://arxiv.org/abs/2012.07421  
   Relevance: protocol/shift-aware benchmarking has broad prior art.

4. Ahmed et al., **Failure Detection in Deep Neural Networks for Medical Imaging** (2022).  
   Source: https://www.frontiersin.org/articles/10.3389/fmedt.2022.919046/full  
   Relevance: uncertainty-based abstention and no-decision mechanisms in medical imaging.

5. Sikaroudi et al., **Hospital-Agnostic Image Representation Learning in Digital Pathology** (2022).  
   Source: https://arxiv.org/abs/2204.02404  
   Relevance: cross-hospital domain shift and generalization in digital pathology.

6. Bungert et al., **Understanding Silent Failures in Medical Image Classification** (2023).  
   Source: https://arxiv.org/abs/2307.14729  
   Relevance: confidence scoring functions may fail to reliably prevent silent failures under distribution shift.

7. Cattelan and Silva, **How to Fix a Broken Confidence Estimator: Evaluating Post-hoc Methods for Selective Classification with Deep Neural Networks** (2024).  
   Source: https://arxiv.org/abs/2305.15508  
   Relevance: selective classification and post-hoc confidence-estimator replacement without retraining.

8. Pignet et al., **Robust sensitivity control in digital pathology via tile score distribution matching** (2025).  
   Source: https://arxiv.org/abs/2502.20144  
   Relevance: nearby digital-pathology/MIL work on sensitivity control under distribution shift and small calibration sets.

These sources do not establish that Candidate A is novel. They identify collision risks and mandatory comparison areas.

## 9. Open evidence and novelty TODOs

- `TODO_EVIDENCE_NEEDED: direct WSI MIL literature on selective prediction, abstention, and risk-coverage with comparable protocol rigor.`
- `TODO_NOVELTY_CHECK_NEEDED: determine whether protocol-family-separated reliability evaluation for WSI MIL has already been explicitly proposed.`
- `TODO_EVIDENCE_NEEDED: prior art on disagreement-based reliability specific to MIL and pathology.`
- `TODO_EVIDENCE_NEEDED: pathology foundation-model studies reporting calibration, uncertainty, abstention, or risk-coverage.`
- `TODO_RESULT_NEEDED: validation-only temperature scaling and predeclared risk-coverage analysis for Candidate A.`

## 10. Current next safe action

Begin Candidate A with a read-only inventory of validation/test prediction artifacts and their protocol provenance. Do not run training or modify method/evaluation code. After the inventory, determine whether validation-only temperature scaling and protocol-separated risk-coverage analysis are feasible under the existing evidence chain.
