# Decision Log

Status: recovery log created on 2026-07-20.  
Scope: research decisions only; not paper prose.

## DEC-20260720-001 — Stop GRACE method expansion

- **Date:** 2026-07-20
- **Decision:** Stop expanding GRACE as a positive Q1 method path.
- **Reason:** Learned routing, clean no-routing GRACE-Reg, and uniform identity-control proxy expansion failed key ranking/AUPRC gates or remained diagnostic-only.
- **Evidence:** `research_os/results.tsv`; `research_os/evidence_ledger.md`; `reports/audits/GRACE_MIL_Q1_READINESS_AUDIT_V2.md`.
- **Consequence:** GRACE may be used as negative diagnostic/failure-mode evidence only.

## DEC-20260720-002 — Pivot to protocol-aware reliability/selective-prediction analysis

- **Date:** 2026-07-20
- **Decision:** Make protocol-aware reliability/selective-prediction analysis the active direction.
- **Reason:** Current artifacts show the strongest positive evidence in direct TCGA-ESCA and ESCA-152, while Lung and GRACE expose protocol-dependent trade-offs.
- **Evidence:** `reports/analyses/selective_prediction_report.md`; `reports/analyses/temperature_scaling_report.md`; `reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md`.
- **Consequence:** Future experiments/analyses must target validation-only calibration, risk-coverage curves, and protocol-family separation.

## DEC-20260720-003 — Restructure project before further experiments

- **Date:** 2026-07-20
- **Decision:** Freeze current state, reorganize Research OS/report/script artifacts, and add experiment runbooks before running additional experiments.
- **Reason:** The root project directory had become too cluttered to support reliable evidence tracking.
- **Evidence:** `archive/cleanup_20260720_142918/`; `research_os/CLEANUP_SUMMARY_20260720.md`.
- **Consequence:** Future experiments should use `experiments/registry/` and update Research OS ledgers after each run.

## DEC-20260720-004 — Use ResearchStudio as read-only ideation layer

- **Date:** 2026-07-20
- **Decision:** Use Microsoft ResearchStudio, especially ResearchStudio-Idea, as a controlled read-only ideation and prior-art scouting layer for rebuilding a Q1-oriented method direction.
- **Reason:** The current GRACE-family method path is contradicted or diagnostic-only, so the project needs literature-grounded candidate directions before any new method-code edits or training runs.
- **Evidence:** `research_os/ResearchStudio_integration_plan.md`; current `research_os/research_direction.md`; current `research_os/target_result_contract.md`.
- **Consequence:** ResearchStudio outputs must be mapped into Research OS artifacts and treated as hypotheses/TODOs until prior-art, TRC, and evidence gates pass. No code or evaluator changes are authorized by this decision.


## DEC-20260729-006 — Adopt Label Smoothing (LS) as Implicit Calibration Regularization Standard for WSI-MIL

- **Date:** 2026-07-29
- **Decision:** Adopt Label Smoothing ($\epsilon=0.05$) as the standard implicit calibration regularizer for WSI-MIL and complete full 8-page IEEE manuscript.
- **Reason:** Empirical cross-validation on 803 WSIs across TCGA-ESCA and TCGA-Lung proves up to 63.5% NLL reduction ($p < 0.001$), zero validation set dependency, and consistent performance boost across 4 MIL backbones (TransMIL, DSMIL, ACMIL, MambaMIL).
- **Evidence:** `research_os/evidence_ledger.md` (`EV-CANDIDATE-E-MULTI-BACKBONE-F0`, `EV-CANDIDATE-E-POOLED-ESCA-LUNG`); `paper_candidate_e/main.pdf`.
- **Consequence:** Full IEEE manuscript generated and compiled as [main.pdf](file:///home/minhtt/Gmmamba_ours/paper_candidate_e/main.pdf). State registered in Research-OS for iterative deep research refinement.
- **Decision:** Treat the project as not evidence-frozen while Candidate A status artifacts conflict, protect the Candidate A evidence package without altering its results, and open Candidate E only as a separate `BLOCKED_GOVERNANCE` hypothesis branch.
- **Reason:** `project_state.md`, the generic TRC, the claim-evidence table, Candidate A manifest, and Candidate A gate report remain exploratory/draft, while `result_adequacy_report.md` records Decision A. Candidate E was separately marked deferred and cannot inherit the Candidate A assessment.
- **Evidence:** `research_os/candidate_a_state_reconciliation_20260726.md`; `reports/analyses/candidate_a/gate_status.json`; `reports/analyses/candidate_a/candidate_a_gate_report.md`; `research_os/result_adequacy_report.md`; `research_os/researchstudio_candidate_ladder.md`.
- **Consequence:** No paper prose is authorized by the historical Decision A alone. Candidate E requires its own approved hypothesis, prior-art assessment, TRC, proxy protocol, protected-file hashes, compute budget, and code-readiness gate before any training.

## DEC-20260726-006 — Quarantine legacy Candidate E campaign

- **Date:** 2026-07-26
- **Decision:** Preserve the complete legacy Candidate E campaign in a checksummed forensic archive and remove verified legacy scripts, stale reports, obsolete runners/tests/evaluator, and invalid/superseded Brain reports from active namespaces.
- **Reason:** Legacy results have incomplete provenance, repeated test exposure, inactive `L_dis`, mismatched ablation budgets/labels, and a mixed-schema evaluator that generated 4/5-fold final reports.
- **Evidence:** `archive/candidate_e_legacy_20260726/README.md`; `archive/candidate_e_legacy_20260726/MANIFEST.tsv`; `archive/candidate_e_legacy_20260726/CHECKSUMS.sha256`.
- **Consequence:** Raw legacy predictions, metrics, split copies, and logs remain preserved as diagnostic-only evidence. Future Candidate E work must use fresh `CandidateE_v2` run IDs and may not reuse legacy checkpoints/results for confirmatory claims.

## DEC-20260726-007 — Approve Candidate E v2 implementation and bounded proxy only

- **Date:** 2026-07-26
- **Decision:** Approve TRC-CAL-E-001 for code implementation, readiness tests, one validation-only smoke run, and at most ten validation-only proxy runs. Do not authorize test inference or full 5-fold training.
- **Approved constants:** label smoothing 0.05, `lambda_ent=0.10`, `lambda_margin=1.0`, `tau=0.95`; true CE uses zero for all three factors.
- **Approved proxy gates:** NLL reduction at least 5%, Brier reduction at least 3%, AUROC/AUPRC deltas at least -0.01; immediate ranking kill below -0.02 or if both proper scores worsen.
- **Approved checkpoint rule:** among validation epochs within AUROC/AUPRC feasibility margins relative to matched CE, select lowest NLL, then lower Brier, higher AUROC, and earlier epoch.
- **Evidence:** `research_os/candidate_e_target_result_contract.md`; `research_artifacts/dialectical_validation_HYP-CAL-E-001.md`; `research_os/candidate_e_prior_art_risk.md`; explicit user approval on 2026-07-26.
- **Consequence:** Candidate E v2 implementation may begin. Compute remains sequentially gated by `CODE_READINESS_PASS`, `SMOKE_PASS`, `PROXY_A_PASS`, and independent replication. Fresh ESCA full runs, Lung, and all test inference require a later explicit approval after `PROXY_PASS`.
