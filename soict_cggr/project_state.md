# project_state.md — CGGR (SOICT 2026)
# DO NOT EDIT MANUALLY — updated by Claude at end of each session.
# Read by Claude at the start of each session.

---

## Identity

project_name: cggr-soict
working_title: "Group Selection from Leave-One-Out Bag Contributions for Hierarchical Mamba WSI-MIL (CGGR)"
paper_type: empirical
target_venue: SOICT 2026
target_venue_tier: workshop
target_abstract_deadline: 2026-09-09
target_deadline: 2026-09-16

---

## Stage

current_stage: 13
stage_name: Result Interpretation / Research Direction Update (PIVOTED)
last_updated: 2026-09-01T09:50:00+07:00
session_count: 3

---

## Hypothesis

original_hypothesis: >
  For hierarchical Mamba-based WSI-MIL (GMMamba backbone), replacing the
  entropy-statistic group router (AHGR) with a learned MLP phi(z_g) that
  predicts each group's leave-one-out marginal contribution delta_g will
  improve slide AUROC over the entropy router.

current_hypothesis: >
  NARROWED / PIVOTED: entropy-guided group reweighting is anti-aligned with
  group importance (rho=-0.257, reproduced). Oracle contribution-grounded
  selection recovers +0.025 AUROC headroom. A learned surrogate phi_topk
  beats entropy but not random at k=3; router-integrated re-training does not
  exceed the AHGR baseline. The primary contribution is the measured
  group-level anti-alignment diagnosis, not the surrogate method.

hypothesis_status: pivoted
hypothesis_notes: >
  PIVOTED at Stage 13 (2026-09-01). See DEC-CGGR-007. Diagnosis-paper framing:
  entropy anti-alignment is the contribution; surrogate improvement is the
  open problem. No further GPU training needed.

---

## Research Direction

research_direction: >
  PIVOTED (v2.0, 2026-09-01). The method-superiority claim (CGGR surrogate
  beats entropy router) is not supported. The contribution is re-framed as a
  DIAGNOSIS paper: we measured that entropy-guided group reweighting (AHGR) is
  anti-aligned with actual group importance in Mamba WSI-MIL (rho=-0.257,
  reproduced), and that oracle contribution-grounded selection recovers
  +0.025 AUROC headroom. A learned surrogate beats entropy but not random-k.
  Primary novelty = measured group-level anti-alignment diagnosis. No further
  GPU training needed.

---

## Stage Progress

completed_stages:
  - 1: Idea Intake              # completed 2026-08-30 — from idea-spark
  - 2: Problem Formulation      # completed 2026-08-30 — HYP-CGGR-001
  - 3: Venue Targeting          # completed 2026-08-30 — SOICT 2026
  - 4: Initial Feasibility      # completed 2026-08-30 — Go
  - 5: Literature Grounding     # completed 2026-08-30 — 114 papers
  - 6: Prior-Art/SOTA Check     # completed 2026-08-30 — threat MEDIUM
  - 7: Gap/Positioning          # completed 2026-08-30 — from idea-spark
  - 8: Contribution Contract    # completed 2026-08-30
  - 9: Target Result Contract   # completed 2026-08-30
  - 10: Experiment Design       # completed 2026-08-30
  - 11: Baseline/Implementation # completed 2026-08-30 — CGGR modules smoke
  - 11.5: Proxy Experiment      # completed 2026-08-30 — PROXY PASS
  - 12: Exploratory Loop        # completed 2026-08-30 — feature ablation + probes
  - 13: Direction Update        # completed 2026-09-01 — PIVOTED to diagnosis-paper

---

## Artifacts

completed_artifacts:
  - paper_brief.md                    # Stage 1
  - hypothesis_registry.md            # Stage 2
  - venue_target.md                   # Stage 3
  - feasibility_report.md             # Stage 4
  - literature_matrix.md              # Stage 5 (114 papers from idea-spark)
  - prior_art_competition_table.md    # Stage 6
  - sota_baseline_table.md            # Stage 6
  - novelty_risk_report.md            # Stage 6
  - contribution_contract.md          # Stage 8
  - target_result_contract.md         # Stage 9
  - experiment_matrix.md              # Stage 10
  - dialectical_validation.md         # Stage 1.5 (APPROVED 8.0)
  - results.tsv                       # Stage 12+ (proxy + probes logged)
  - experiment_notes.md               # Stage 12
  - research_direction.md             # Stage 13 (v2.0 pivoted)
  - decision_log.md                   # DEC-CGGR-001..007
  - Meta_Ours/cggr/                   # implementation modules

missing_artifacts:
  - result_adequacy_report.md  # reason: Stage 16 — after diagnosis-paper evidence is assembled
  - evidence_ledger.md         # reason: Stage 17
  - claim-evidence-table.md    # reason: Stage 17
  - paper_outline.md           # reason: Stage 18 (paper deferred)

---

## Blockers

active_blockers: []

---

## TODO Markers

active_todo_count: 0
active_todos: []

---

## Hypotheses Registry

active_hypotheses:
  - id: HYP-CGGR-001
    statement: "Entropy-guided group reweighting (AHGR) is anti-aligned with
                actual group importance in Mamba WSI-MIL; oracle
                contribution-grounded selection recovers +0.025 AUROC headroom;
                a learned surrogate beats entropy but not random-k."
    status: pivoted (diagnosis framing)
    evidence: "rho=-0.257 reproduced (fold 0); oracle top-3 0.9432 vs full
               0.9183; phi_topk 0.9248 vs random 0.9266 at k=3; CGGR v1
               val_best 0.871 vs AHGR 0.917 (aborted epoch 36)"

---

## Experiments

active_experiments: []

current_best_result:
  metric: slide_auc
  value: null
  experiment_id: null
  dataset: TCGA-NSCLC
  note: baseline AHGR AUROC to be re-established in Stage 4/11

---

## Evidence

evidence_status:
  total_claims: 0
  claims_with_evidence: 0
  fraction: "0/0"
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
  appendix:       n/a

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

current_gate: "Stage 5 — Literature Grounding (no hard gate until Stage 6)"
gate_criteria_met: []

---

## Next Action

next_safe_action: >
  Stage 13 complete — PIVOTED to diagnosis-paper. The CGGR investigation is
  concluded. All evidence is logged. Paper writing deferred per user request.
  Next action: await user instructions (diagnosis-paper writing or new direction).

---

## Decision Summary (Last 3)

- DEC-CGGR-001: Selected SOICT 2026 as target venue (deadline 2026-09-15, ~2 weeks from today) (2026-08-30)
