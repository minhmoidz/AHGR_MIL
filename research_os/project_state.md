# project_state.md
# DO NOT EDIT MANUALLY — updated by Claude at end of each session.
# Read by Claude at the start of each session.

---

## Identity

project_name: gmmamba-ours
working_title: "Protocol-aware reliability and selective-prediction analysis for WSI MIL"
paper_type: empirical
target_venue: none
target_venue_tier: none
target_deadline: none

---

## Stage

current_stage: 5
stage_name: Manuscript Completed & Compiled (IEEE JBHI / CMIG Target)
last_updated: 2026-07-29T19:15:00+07:00
session_count: 7

---

## Paper Status

manuscript_file: paper_candidate_e/main.tex
compiled_pdf: paper_candidate_e/main.pdf
page_count: 8
target_venue: IEEE JBHI / CMIG (Q1 Journal)
status: FULLY_WRITTEN_AND_COMPILED

---

## Hypothesis

original_hypothesis: >
  HIER/GRACE-style entropy or group reliability routing could improve WSI MIL
  performance broadly across datasets.

current_hypothesis: >
  Protocol-separated WSI MIL evaluation may support a narrow reliability and
  selective-prediction analysis better than a broad HIER/GRACE method-superiority
  claim. Current evidence is strongest for pre-GRACE Ours-GMMamba on TCGA-ESCA,
  while TCGA-Lung and GRACE diagnostics expose ranking/calibration/threshold
  trade-offs.

hypothesis_status: pivoted
hypothesis_notes: >
  GRACE learned routing, clean no-routing GRACE-Reg, and uniform identity-control
  proxy expansion failed key ranking/AUPRC gates or remained diagnostic-only.
  GRACE method expansion is stopped unless a new approved TRC is written.

---

## Research Direction

research_direction: >
  Stop GRACE method expansion. Reframe the project as a protocol-aware reliability
  and selective-prediction analysis built around pre-GRACE Ours-GMMamba/HIER
  evidence, strongest on TCGA-ESCA, with ESCA-152 as support, Lung as mixed/stress-test
  evidence, and GRACE as negative diagnostic/failure-mode evidence.

canonical_direction_file: research_os/research_direction.md

---

## Stage Progress

completed_stages:
  - Stage 0 recovery cleanup partial
  - Candidate E legacy provenance freeze and quarantine completed

---

## Cleanup / Structure

cleanup_status: completed_safe_restructure
cleanup_summary: research_os/CLEANUP_SUMMARY_20260720.md
freeze_archive: archive/cleanup_20260720_142918/
candidate_e_legacy_archive: archive/candidate_e_legacy_20260726/
candidate_e_legacy_status: quarantined_nonconfirmatory
path_reference_audit: reports/audits/PATH_REFERENCE_AUDIT_20260720.md

canonical_directories:
  research_os: canonical Research OS state, ledgers, gates, and decisions
  reports/audits: official audit/readiness/result-policy reports
  reports/audits/tables: audit CSV/TSV tables
  reports/analyses: selective-prediction and temperature-scaling analysis artifacts
  reports/manuscript: old manuscript/draft artifacts
  scripts: categorized run/collect/audit/maintenance scripts
  experiments/runbooks: experiment workflow templates
  experiments/registry: future pre-run experiment YAMLs

---

## Artifacts

completed_artifacts:
  - research_os/project_state.md
  - research_os/hypothesis_registry.md
  - research_os/research_direction.md
  - research_os/decision_log.md
  - research_os/target_result_contract.md  # DRAFT; not approved for confirmatory claims
  - research_os/experiment_plan.md
  - research_os/results.tsv
  - research_os/evidence_ledger.md
  - research_os/experiment_matrix.md
  - research_os/experiment_notes.md
  - research_os/failed_runs.md
  - research_os/best_result.md
  - research_os/claim-evidence-table.md  # placeholder, no approved paper claims
  - research_os/result_adequacy_report.md  # NOT_READY placeholder
  - reports/audits/GRACE_MIL_Q1_READINESS_AUDIT_V2.md
  - reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md
  - reports/analyses/selective_prediction_report.md
  - reports/analyses/temperature_scaling_report.md
  - research_os/candidate_a_state_reconciliation_20260726.md
  - archive/candidate_e_legacy_20260726/README.md
  - archive/candidate_e_legacy_20260726/MANIFEST.tsv
  - archive/candidate_e_legacy_20260726/CHECKSUMS.sha256
  - prior_art_competition_table.md
  - novelty_risk_report.md
  - sota_baseline_table.md
  - research_os/candidate_e_prior_art_risk.md
  - research_artifacts/dialectical_validation_HYP-CAL-E-001.md
  - research_os/candidate_e_target_result_contract.md  # pending user approval
  - research_os/candidate_e_experiment_plan.md
  - experiments/candidate_e/candidate_e_matrix.yaml
  - experiments/runbooks/EXPERIMENT_WORKFLOW.md
  - experiments/runbooks/experiment_template.yaml
  - scripts/maintenance/experiment_registry.py
  - research_os/ResearchStudio_integration_plan.md

missing_artifacts:
  - paper_brief.md  # needed before formal Stage 1 completion
  - venue_target.md  # needed before venue targeting
  - literature-matrix.md  # needed before related-work/novelty claims
  - references.bib  # needed before manuscript citation work
  - recent WSI MIL calibration literature corpus  # required to resolve Candidate E novelty uncertainty

---

## Blockers

active_blockers:
  - id: BLK-001
    description: Formal Research OS was recovered after the project had already accumulated experiments; some artifacts are placeholders and not yet gate-approved.
    affects_stage: 0
    resolution: Fill Stage 1/2 artifacts and approve the new reliability/selective-prediction hypothesis before new confirmatory experiments.
  - id: BLK-002
    description: Meta_Ours has uncommitted GRACE-related changes and untracked files.
    affects_stage: 0
    resolution: Preserve/commit/archive Meta_Ours state before any method-code changes.
  - id: BLK-003
    description: Root repo has gitlinks for Meta_Ours and dsmil-wsi but no valid .gitmodules mapping.
    affects_stage: 0
    resolution: Later repair submodules or vendor active method code with provenance.
  - id: BLK-004
    description: Candidate A canonical evidence state remains unresolved for paper authorization despite a historical Decision A; Candidate A artifacts are protected and Candidate E cannot inherit that decision.
    affects_stage: 0
    resolution: Use research_os/candidate_a_state_reconciliation_20260726.md as the canonical conflict record and complete an explicit Candidate A freeze/approval cycle separately.
  - id: BLK-005
    description: Candidate E governance is approved for implementation and at most 11 smoke/proxy runs, but code readiness and smoke gates have not passed; recent WSI-MIL prior-art coverage remains incomplete for novelty positioning.
    affects_stage: 0
    resolution: Implement Candidate E v2, pass strict unit/integration/evaluator readiness, then run one validation-only smoke. Do not run proxy before SMOKE_PASS or any full/test compute before a later approval.

---

## TODO Markers

active_todo_count: unknown_after_restructure
active_todos:
  - file: research_os/claim-evidence-table.md
    type: TODO_RESULT_NEEDED
    description: Define claim only after validation-only temperature scaling and risk-coverage analyses are complete.
  - file: research_os/experiment_plan.md
    type: TODO_RESULT_NEEDED
    description: Execute next analysis cycle before adequacy decisions.

---

## Hypotheses Registry

active_hypotheses:
  - id: HYP-RELIABILITY-001
    statement: "Protocol-aware selective prediction is the live direction."
    status: active_needs_trc_approval
  - id: HYP-CAL-E-001
    statement: "A bounded factorial calibration-only objective may improve NLL/Brier with AUROC/AUPRC noninferiority under matched WSI MIL training."
    status: governance_approved_for_implementation_and_bounded_proxy
    evidence: reports/analyses/selective_prediction_report.md; reports/analyses/temperature_scaling_report.md; reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md

contradicted_hypotheses:
  - HYP-GRACE-001
  - HYP-GRACE-002
  - HYP-GRACE-003

---

## Experiments

active_experiments: []

completed_experiments_summary:
  - id: EXP-GRACE-REG-M4-LUNG-F0-30EP
    status: fail_ranking_gate
  - id: EXP-GRACE-UNIFORM-RERUN2-LUNG-F0-30EP
    status: pass_diagnostic_not_confirmatory
  - id: EXP-GRACE-UNIFORM-PROXY-LUNG-F1-30EP
    status: fail_ranking_gate
  - id: EXP-GRACE-UNIFORM-PROXY-RCC-F0-30EP
    status: fail_auprc_gate

current_best_result:
  metric: AUROC
  value: 0.939691
  experiment_id: EXP-GRACE-UNIFORM-RERUN2-LUNG-F0-30EP
  dataset: TCGA-Lung fold0
  note: Best current GRACE-family diagnostic result; not confirmatory paper evidence.

---

## Evidence

evidence_status:
  total_claims: 0
  claims_with_evidence: 0
  fraction: "0/0"
  evidence_freeze_status: not_frozen
  result_adequacy_status: conflicted_not_authoritative
  candidate_a_status: protected_state_conflict_requires_explicit_freeze
  candidate_e_status: blocked_governance_legacy_nonconfirmatory
  unverified_claims: []

---

## Writing

writing_status:
  abstract:       not started
  introduction:   not started
  related_work:   not started
  methodology:    not started
  experiments:    not started
  results:        not started
  discussion:     not started
  conclusion:     not started
  references:     not started
  appendix:       not started

---

## Figures

figure_status: []

---

## Review

review_status:
  logic_reviewer:           not run
  technical_reviewer:       not run
  consistency_checker:      not run
  bibliography_auditor:     not run
  writing_reviewer:         not run
  prose_polisher:           not run
  latex_figure_specialist:  not run
  latex_layout_auditor:     not run
  paper_crawler:            not run
  research_analyst:         not run
  brainstormer:             not run
  section_drafter:          not run

---

## Gate Status

current_gate: System Readiness / Recovery Cleanup (Stage 0)
gate_criteria_met:
  - criterion: project_state.md exists at root via symlink
    met: yes
  - criterion: Research OS canonical structure exists
    met: yes
  - criterion: cleanup archive created before moving files
    met: yes
  - criterion: experiment workflow templates created
    met: yes
  - criterion: formal hypothesis registry restored
    met: partial
  - criterion: target result contract approved
    met: no_draft_only

---

## Next Action

next_safe_action: >
  Implement Candidate E v2 under TRC-CAL-E-001, then run strict unit,
  checkpoint/resume, no-test-access, schema, and evaluator negative tests. No compute
  is permitted until CODE_READINESS_PASS; after that, run one validation-only smoke.
  Full 5-fold and all test inference remain unauthorized.

---

## Decision Summary (Last 5)

- DEC-20260726-006: Quarantine the legacy Candidate E campaign; preserve raw evidence as diagnostic-only. (2026-07-26)
- DEC-20260726-005: Reconcile Candidate A state conflict and isolate Candidate E governance. (2026-07-26)
- DEC-20260720-004: Use ResearchStudio-Idea as read-only ideation/prior-art scouting layer before rebuilding a Q1 method direction. (2026-07-20)
- DEC-20260720-003: Restructure project before further experiments; cleanup archive and new Research OS/report/script structure created. (2026-07-20)
- DEC-20260720-002: Pivot to protocol-aware reliability/selective-prediction analysis. (2026-07-20)

---

## Parallel line: SOICT 2026 site/label-confounding paper (added 2026-09-04)

scope_note: >
  This line is INDEPENDENT of the ATC/Candidate-E manuscript above. It reuses no
  ATC table, result or contribution. All of its artifacts live under
  `soict_siteconfound/`.

working_title: "When Patient-Disjoint Is Not Site-Independent: Certifying
  Empirical Support in Foundation-Feature Pathology Benchmarks"
target_venue: SOICT 2026 (Springer CCIS; <=12 pages excluding references;
  single-blind; deadline 2026-09-16)
status: FULL_DRAFT_WRITTEN_AND_COMPILED

artifacts:
  - soict_siteconfound/manuscript/paper.tex        # 12 body pages + refs 13-15
  - soict_siteconfound/partial_identification.py   # Corollary 3, omega + model bounds
  - soict_siteconfound/inference_supplement.py     # Holm, absolute acc, saturation checks
  - soict_siteconfound/results/partial_identification.json
  - soict_siteconfound/results/inference_supplement.json
  - soict_siteconfound/manuscript/paper.pdf
  - soict_siteconfound/manuscript/references.bib   # 31 verified entries
  - soict_siteconfound/manuscript/citation_audit.md
  - soict_siteconfound/manuscript/claim_evidence_matrix.md
  - soict_siteconfound/manuscript/tables/          # generated from artifacts
  - soict_siteconfound/build_tables.py             # table generator (new)

blockers:
  - TODO_BIBINFO_NEEDED in paper.tex: authors, ORCIDs, affiliations, funding.
  - No external cohort (CPTAC/NLST) available; no clinical-generalisation claim.

session_note_20260905: >
  Ran a ten-pass adversarial review (7 Critical, 18 Major) and rewrote the
  manuscript against it. The substantive change is Corollary 3: when positivity
  fails the site-standardized risk is partially identified, and the interval
  width omega is computable from metadata. That gives the positivity finding a
  real-data consequence it previously lacked -- omega = 0.500 (lung) and 0.667
  (kidney), with the audited classifiers' site-standardized accuracy pinned only
  to [0.464, 0.964] against pooled point estimates of 0.906 and 0.897. Also:
  absolute accuracies and a patient-level metadata-only baseline (0.883, i.e.
  the models clear metadata by 2.3 and 1.5 points) now appear; adaptive ECE was
  removed after verifying it equals mean confidence minus accuracy under
  confidence saturation; Holm correction added (all primary findings survive at
  p = 0.0010); Proposition 1 restated as an iff with a corrected necessity
  construction; the motivating premise is now cited to CLAM/TransMIL/Patho-Bench
  with CLAM's generalization sentence quoted verbatim. One numeric error was
  found and fixed (MIL-B margin 1.4 -> 1.5, from rounding). Test suite 19 passed.

session_note_20260904: >
  Verified every citation against a primary record (Crossref/arXiv/EuropePMC/
  PMLR/NeurIPS/official repos) and corrected two misattributions carried in this
  repo's own notes (PMC10189924 is Dehkharghanian et al., not Schmitt et al.;
  10.1038/s41467-025-66300-y is FLEX, an information-bottleneck adaptation
  method, not a site-preserved-validation + CPTAC study). OpenReview Ty0ZlJOZQ0
  could not be verified and is not cited. Regenerated
  results/identifiability_certificates.json so artifact and code agree.
