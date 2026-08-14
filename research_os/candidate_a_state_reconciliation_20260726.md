# Candidate A State Reconciliation — 2026-07-26

Status: **CANONICAL RECONCILIATION RECORD**  
Scope: Research OS governance; not paper prose.

## Purpose

Resolve the conflicting Candidate A status artifacts before Candidate E is registered or any new method compute is authorized. This record does not change Candidate A result values and does not authorize a paper claim.

## Conflicting artifacts observed

| Artifact | Recorded status |
|---|---|
| `research_os/project_state.md` | Stage 0; evidence not frozen; result adequacy not ready |
| `research_os/target_result_contract.md` | DRAFT; cannot support paper prose |
| `research_os/claim-evidence-table.md` | DRAFT/EMPTY; no submission-ready claims |
| `reports/analyses/candidate_a_manifest.yaml` | `status: exploratory` |
| `reports/analyses/candidate_a/gate_status.json` | `status: EXPLORATORY`; next action is validation-fitted temperature scaling/report |
| `reports/analyses/candidate_a/candidate_a_gate_report.md` | EXPLORATORY / DIAGNOSTIC ONLY |
| `research_os/result_adequacy_report.md` | `DECISION_A`; claims Stage 16 pass and writing authorization |

These statuses cannot all be authoritative simultaneously.

## Canonical interpretation

1. Candidate A's prediction/replay/provenance package is preserved as a protected evidence package and must not be overwritten by Candidate E work.
2. The project-level authoritative state remains **not evidence-frozen and not authorized for paper prose** because the TRC and claim-evidence chain are not consistently approved across canonical artifacts.
3. `research_os/result_adequacy_report.md` is retained as an important historical assessment, but its Decision A does not independently override the exploratory manifest, exploratory gate status, draft TRC, empty claim-evidence table, or Stage 0 project state.
4. Candidate A requires a separate, explicit reconciliation/freeze decision before any Candidate A performance language is treated as submission-ready.
5. Candidate E is a new conditional hypothesis branch. It does not inherit Candidate A's result-adequacy decision, evidence IDs, or writing authorization.
6. Candidate E legacy results remain diagnostic-only and cannot be used to retroactively authorize the branch.

## Protected Candidate A paths

- `reports/analyses/candidate_a/`
- `reports/analyses/candidate_a_manifest.yaml`
- `reports/analyses/candidate_a_core.py`
- `research_os/result_adequacy_report.md`

The current hashes for 187 protected files are frozen at:

- `archive/candidate_e_legacy_20260726/prechange_state/candidate_a_protected_hashes.tsv`

## Candidate E boundary

Candidate E remains `BLOCKED_GOVERNANCE` until all of the following are complete:

- a falsifiable Candidate E hypothesis is registered and dialectically approved;
- prior-art collision risk is assessed;
- a Candidate E-specific TRC is explicitly approved;
- proxy folds, metrics, thresholds, protected files, and compute budget are frozen;
- Candidate E v2 code passes implementation-readiness tests;
- no method compute is run before those gates pass.

## Consequence

- No Candidate A artifact is modified to support Candidate E.
- No Candidate E result is added to Candidate A tables or evidence IDs.
- No paper prose is authorized by this reconciliation record.
- The next safe action is Candidate E governance preparation and user approval, not training.
