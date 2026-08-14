# Hypothesis Registry

Status: recovery artifact created after project cleanup on 2026-07-20.  
Scope: research planning only; not paper prose.

## Registry rules

- Every future experiment must reference one hypothesis ID.
- Hypotheses must be falsifiable before compute is spent.
- Failed or contradicted hypotheses must remain logged; do not delete them.
- No performance or novelty claim may be made from this registry alone.

## HYP-GRACE-001 — Learned reliability routing improves WSI MIL

- **Status:** CONTRADICTED / DIAGNOSTIC_ONLY
- **Type:** historical GRACE method hypothesis
- **Statement:** If group-level leave-one-out JS disagreement can train a learned uncertainty head, then learned reliability routing should improve or preserve Lung AUROC/AUPRC while improving calibration/threshold metrics versus same-fold P6 baseline.
- **Primary evidence:** `research_os/results.tsv`; `research_os/evidence_ledger.md`; `reports/audits/GRACE_MIL_Q1_READINESS_AUDIT_V2.md`.
- **Observed outcome:** Learned routing Lung fold-0 produced valid outputs but failed ranking gate: AUROC and AUPRC dropped materially versus the frozen same-fold baseline, with NLL worsening.
- **Allowed use:** Negative diagnostic evidence for reliability-routing failure modes.
- **Forbidden use:** Do not claim learned reliability routing improves WSI MIL or is the key mechanism.

## HYP-GRACE-002 — Clean GRACE-Reg/no-routing preserves ranking while improving calibration

- **Status:** CONTRADICTED / STOP_METHOD_PATH
- **Type:** historical GRACE-Reg rescue hypothesis
- **Statement:** If the useful GRACE signal comes from bag-consistent group-level auxiliary regularization rather than routing, then routing-off GRACE-Reg should preserve Lung fold-0 AUROC/AUPRC within the predeclared gate while improving at least one calibration/threshold metric.
- **Primary evidence:** `research_os/results.tsv`; `research_os/evidence_ledger.md`; `reports/audits/GRACE_MIL_Q1_READINESS_AUDIT_V2.md`.
- **Observed outcome:** Clean no-routing GRACE-Reg improved some threshold/calibration-like metrics but violated AUROC and AUPRC kill criteria and worsened NLL.
- **Allowed use:** Negative evidence against expanding clean GRACE-Reg as a Q1 method.
- **Forbidden use:** Do not claim clean GRACE-Reg preserves Lung ranking.

## HYP-GRACE-003 — Uniform identity-control generalizes beyond Lung fold-0

- **Status:** CONTRADICTED / DIAGNOSTIC_ONLY
- **Type:** historical uniform-control proxy hypothesis
- **Statement:** If the uniform identity-control captures a reproducible GRACE-family benefit, then Lung fold-1 and RCC fold-0 proxies should avoid ranking/AUPRC failure while preserving or improving calibration/threshold metrics.
- **Primary evidence:** `research_os/results.tsv`; `research_os/evidence_ledger.md`; `research_os/experiment_notes.md`.
- **Observed outcome:** Lung fold-1 failed AUROC/AUPRC non-inferiority, and RCC fold-0 failed AUPRC with mixed task/calibration behavior.
- **Allowed use:** Diagnostic evidence that fold-0 success did not generalize cleanly.
- **Forbidden use:** Do not claim uniform identity-control rescues GRACE or generalizes across folds/datasets.

## HYP-RELIABILITY-001 — Protocol-aware selective prediction is the live direction

- **Status:** ACTIVE / NEEDS_TRC
- **Type:** pivot analysis hypothesis
- **Statement:** If prediction-level WSI MIL evaluation is separated by protocol family and assessed with discrimination, calibration, and risk-coverage metrics, then pre-GRACE Ours-GMMamba/HIER evidence will support a narrow protocol-aware reliability/selective-prediction analysis better than a broad GRACE/HIER method-superiority claim.
- **Primary evidence so far:** `reports/analyses/selective_prediction_report.md`; `reports/analyses/temperature_scaling_report.md`; `reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md`.
- **Required next evidence:** validation-only temperature scaling; predeclared risk-coverage curves/tables; protocol-family matrix; prior-art check.
- **Allowed use:** Planning direction for the next structured analysis cycle.
- **Forbidden use:** Do not claim universal calibration improvement, SOTA, or broad generalization until gates pass.

## HYP-CAL-E-001 — Calibration-only training improves proper scoring rules without material ranking loss

- **Status:** GOVERNANCE_APPROVED_FOR_IMPLEMENTATION_AND_BOUNDED_PROXY
- **Type:** conditional Candidate E v2 finite-sample factorial hypothesis
- **Statement:** Under finite-sample WSI MIL training with a completely matched true-CE baseline, experimentally separable factors—label smoothing, normalized entropy anti-saturation, and an exploratory maximum-confidence margin—may reduce held-out NLL and Brier score while keeping AUROC and AUPRC within predeclared noninferiority margins. The hypothesis is supported only if the effect replicates on an independent validation proxy and is not dominated by simpler factors or validation-only temperature scaling.
- **Mechanism boundary:** the factors are not assumed to be mechanistically independent; the max-softmax margin is an exploratory regularizer, not a principled or novel calibration objective.
- **Primary calibration endpoints:** NLL and Brier score.
- **Hard safety endpoints:** AUROC and AUPRC noninferiority.
- **Supportive endpoints:** ECE10, classwise calibration, accuracy, macro-F1, AURC, risk at 70/80/90/95% coverage, and high-confidence errors.
- **Matched baseline:** true CE with `label_smoothing=0`, `lambda_ent=0`, and `lambda_margin=0` on the same code path, split, seed, optimizer, scheduler, checkpoint rule, and epoch budget.
- **Required control:** raw CE, CE plus validation-only temperature scaling, raw Candidate E, and Candidate E plus validation-only temperature scaling.
- **Falsification conditions:** reject or narrow the hypothesis if NLL/Brier do not improve consistently, if AUROC/AUPRC cross the registered kill margins, if the signal fails independent proxy replication, if a simpler factor explains all benefit, or if CE plus validation-only temperature scaling dominates the raw Candidate E objective on both primary endpoints without additional Candidate E+TS value.
- **Dialectical score:** 7.4/10; fatal flaw NO after revised framing.
- **Validation status:** APPROVED_FOR_BOUNDED_PROXY_PLANNING.
- **Validation file:** `research_artifacts/dialectical_validation_HYP-CAL-E-001.md`.
- **Prior-art status:** overall threat HIGH; component novelty is not defensible. See `research_os/candidate_e_prior_art_risk.md`.
- **Legacy evidence status:** `archive/candidate_e_legacy_20260726/` is diagnostic-only and cannot approve or confirm this hypothesis.
- **Required next gates:** Candidate E-specific TRC; proxy matrix and budget approval; code-readiness and smoke pass.
- **Allowed use:** governance and bounded proxy planning only.
- **Forbidden use:** no method, novelty, calibration-superiority, generalization, or clinical-reliability claim before confirmatory adequacy and evidence freeze.
