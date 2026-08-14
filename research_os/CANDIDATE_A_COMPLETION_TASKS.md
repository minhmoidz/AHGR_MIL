# Candidate A Evidence-Freeze and Paper-Readiness Task List

**Created:** 2026-07-29  
**Owner:** Research lead / delegated agents  
**Primary objective:** Determine whether the pre-GRACE Candidate A / Ours-GMMamba evidence can be frozen honestly and prepared for a paper.  
**Secondary objective:** Preserve Candidate E v2 as a bounded research branch, but do not use it for paper claims unless a new, valid adequacy cycle passes.

---

## 0. Executive decision

### Current authoritative status and rebuild decision

**Current Candidate A evidence status: `DECISION_D / FREEZE_REJECTED / REVERT_TO_DEVELOPMENT`.** The controlling state is `research_os/result_adequacy_report.md`, not the stale historical `DECISION_A` wording in `research_os/candidate_a_state_reconciliation_20260726.md`.

The original root Candidate A run (`results/Ours-GMMamba/.../v_temp2_cga_ls_cls`) is `UNVERIFIABLE` because its root prediction/config artifacts are missing. The historic values below are **legacy reference values only**; they are not approved claims, not a target to reproduce, and not a basis for paper prose.

A fresh, independent Candidate A rebuild is technically feasible because the registered historical worktree `.claude/worktrees/agent-a09c61b0ec7e36713` preserves architecture source, configs, checkpoints, logs, and historical prediction sidecars at commit `72a5bbfe3e0ebde4742c60e2a3244d31ec015763`. The rebuild must reproduce the architecture under a new test-blind protocol; it must never relabel the historical campaign as verified.

### Legacy reference only — historical Candidate A table

The historical Candidate A adequacy report records the following Direct TCGA-ESCA 5-fold OOF values:

| Method | Accuracy | AUROC | AUPRC | ECE10 | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Ours-GMMamba (`v_temp2_cga_ls_cls`) | 0.9423 | 0.9749 | 0.9807 | 0.0259 | 0.1946 | 0.0509 |
| MambaMIL base | 0.9231 | 0.9394 | 0.9474 | 0.0585 | 0.5304 | 0.0714 |
| TransMIL base | 0.9167 | 0.9530 | 0.9376 | 0.0655 | 0.4000 | 0.0687 |
| DSMIL base | 0.8910 | 0.9594 | 0.9650 | 0.0785 | 0.2979 | 0.0856 |
| ACMIL base | 0.8910 | 0.9552 | 0.9622 | 0.0307 | 0.2777 | 0.0829 |
| GMMamba base | 0.8654 | 0.9342 | 0.9292 | 0.1197 | 0.9969 | 0.1166 |
| IBMIL base | 0.8654 | 0.9375 | 0.9569 | 0.1859 | 0.4808 | 0.1449 |

**Important:** These numbers are historical legacy references, not valid candidate claims. The original root-side Ours prediction/config files are missing, and baseline replay has unresolved duplicate/ECE/NLL discrepancies. A fresh rebuild must not target numerical agreement with this table because the historical trainer accessed test data during model selection. No manuscript claim may be based on these values.

### Candidate E status

Do **not** prioritize Candidate E for a submission paper now.

- `results/candidate_e/confirmatory/FINAL_EVALUATION_REPORT.json` is `REJECTED`.
- Candidate E ESCA shows a strong NLL signal, but bootstrap gates for AUROC, AUPRC, and Brier did not all pass.
- Candidate E Lung has mixed/failing LS folds and incomplete test-audit provenance.
- Multi-backbone results are not consistent: DSMIL improves under LS, while TransMIL and ACMIL worsen on NLL/Brier; the verified summary covers three backbones, not four.
- The bounded Focal v2 proxy at `results/CandidateE_v2/focal_esca_fold0/` finished on 2026-07-29 with `status: INCONCLUSIVE`. It is a validation-only ESCA fold-0 run (92 train / 33 validation), has `baseline_metrics: null`, uses 50 epochs rather than the registered 15-epoch proxy budget, and selected epoch 0 pending a proxy gate. It cannot support a CE-vs-Focal comparison or any paper claim.
- `results/candidate_e/ablation_epsilon/epsilon_ablation.json` and the corresponding `paper_candidate_e/figures/epsilon_ablation.{png,pdf}` are not trained epsilon ablations. `scripts/run_epsilon_ablation.py` transforms/interpolates existing CE and LS probabilities for most epsilon values. The output is diagnostic-only and must not support a train-time epsilon-sensitivity claim or manuscript figure.
- `paper_candidate_e/main.tex` and `main.pdf` were updated after the Focal/Epsilon workflow, but remain an unsafe, non-submission draft. Existing Focal, epsilon, multi-backbone, pooled, Lung, and temperature-scaling claims must be reconciled against raw, protocol-valid evidence before reuse.

### Venue outlook after a successful independent rebuild

| Target | Current assessment | Preconditions |
|---|---|---|
| CMIG / IEEE JBHI (Q1) | Possible future target, not yet submission-ready | New full provenance chain, clean five-fold OOF evidence, matched controls/ablations, verified prior-art and a realistic ESCA-primary/Lung-limited framing |
| MICCAI main / IEEE TMI | Not recommended yet | Requires materially stronger novelty, broader independent/external validation, and fully auditable multi-cohort evidence |
| MIDL / strong workshop / Q2--Q3 domain journal | Fallback if fresh evidence scope remains narrow | Narrow to a protocol-aware reliability analysis; do not claim broad method superiority |

---

## 1. Non-negotiable safeguards

Every delegated agent must read this section before changing anything.

1. **No final paper prose** (abstract, introduction, related work, method claims, results claims, conclusion) until Candidate A passes an explicit evidence-freeze and adequacy decision.
2. Do not edit, delete, regenerate, overwrite, or rename these protected paths:
   - `data/`, `data_cache/`, `splits/`
   - `Meta_Ours/`, `dsmil-wsi/`, `GMMamba/`, `MambaMIL/`, `TransMIL/`, `ACMIL/`, `IBMIL/`
   - `archive/cleanup_20260720_142918/`
   - `archive/candidate_e_legacy_20260726/`
   - `archive/pending_review_20260729/`
   - `results/CandidateE_v2/`
3. Do not alter the canonical split CSVs or evaluator code while reconciling evidence. If a discrepancy demands a code or split change, stop and create a separate proposed experiment/recovery task.
4. Do not start Candidate E full 5-fold, Lung, or test-inference compute. Candidate E v2 is limited by `research_os/candidate_e_target_result_contract.md` and `experiments/candidate_e/candidate_e_matrix.yaml`.
5. Do not treat historical GRACE results or legacy Candidate E results as positive method evidence.
6. Never substitute a validation metric for a test/OOF metric. Every output table must label its protocol and split.
7. Preserve all failed, contradictory, and diagnostic artifacts. Never cherry-pick only favorable folds.
8. Do not commit, reset, clean, rebase, or stage unrelated working-tree changes.
9. Do not treat `paper_candidate_e/main.tex`, `main.pdf`, its Focal table, or its epsilon figure as validated evidence. Do not add numerical claims to this manuscript and do not use it as a source of truth during evidence reconciliation.
10. Do not rerun `scripts/run_epsilon_ablation.py` as scientific compute. Its present implementation derives most epsilon points by transforming existing predictions rather than training independently pre-registered models.
11. The historical source/worktree is **read-only reference material**. Do not modify `.claude/worktrees/agent-a09c61b0ec7e36713/`, restore its legacy results into root `results/`, or run its `code/run_ours.py`/`code/core_ours.py` as fresh training.
12. Do not import or adapt current `Meta_Ours/` for the Candidate A rebuild. It is a later HIER/IER/GRACE branch, not the historical Candidate A architecture.
13. Every fresh Candidate A output must use the new namespace `results/CandidateA_Rebuild/<run-id>/`, have `evidence_class: independent_rebuild`, and remain exploratory until a fresh Result Adequacy Decision A plus Evidence Freeze.
14. No fresh Candidate A trainer may load a full split CSV, test split, test H5 feature, test loader, or historical grouping cache (`*.pkl`). Test inference must be a distinct, later, explicitly authorized program.

---

## 2. Durable tmux execution protocol (mandatory)

All delegated tasks that run scripts, replay metrics, hash files, scan large directories, generate reports, compile documents, or perform any work expected to outlive an SSH connection **must run inside a new detached tmux session**. A conversational agent may inspect files first, but the actual task runner must be launched through tmux.

### 2.1 Session rules

1. Create a unique session name: `gmmamba-<task-id-lowercase>-<UTC timestamp>`.
2. Never attach to, kill, rename, or reuse existing sessions such as `proc2_acmil_focal`, `candidate-e*`, `lung-*`, or `research-*`.
3. Create a task-specific log directory: `logs/agent_tasks/<TASK_ID>_<UTC timestamp>/`.
4. Write the exact command, start time, end time, exit code, stdout/stderr, and produced artifact list to that directory.
5. Keep the tmux window open after the task exits so its final output can be inspected after reconnecting.
6. A task runner must use absolute paths and begin with `cd /home/minhtt/Gmmamba_ours`.
7. The runner must not start GPU training or test inference unless an explicit task below authorizes it. The current plan authorizes **no new Candidate E training** and only the Candidate A Gate R3 validation-only smoke after R0--R2 pass and the user explicitly approves that smoke.

### 2.2 Standard launch pattern

Before starting a task, create `runner.sh` in that task's log directory. The script must use `set -Eeuo pipefail`, redirect output through `tee`, persist the exit code, and leave tmux open. Adapt `<COMMAND>` only to the assigned task.

```bash
TASK_ID="A1"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SESSION="gmmamba-${TASK_ID,,}-${STAMP}"
LOG_DIR="/home/minhtt/Gmmamba_ours/logs/agent_tasks/${TASK_ID}_${STAMP}"
mkdir -p "$LOG_DIR"

cat > "$LOG_DIR/runner.sh" <<'RUNNER'
#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/minhtt/Gmmamba_ours
printf 'started_at=%s\n' "$(date -u +%FT%TZ)" | tee "$LOG_DIR/metadata.txt"
printf 'cwd=%s\n' "$PWD" | tee -a "$LOG_DIR/metadata.txt"
printf 'command=<COMMAND>\n' | tee -a "$LOG_DIR/metadata.txt"

set +e
<COMMAND> 2>&1 | tee "$LOG_DIR/terminal.log"
status=${PIPESTATUS[0]}
set -e
printf 'finished_at=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$status" | tee -a "$LOG_DIR/metadata.txt"
printf 'Task finished. Review %s before closing this tmux session.\n' "$LOG_DIR"
exec bash
RUNNER
chmod +x "$LOG_DIR/runner.sh"

tmux new-session -d -s "$SESSION" "LOG_DIR='$LOG_DIR' bash '$LOG_DIR/runner.sh'"
printf 'Started tmux session: %s\nLogs: %s\n' "$SESSION" "$LOG_DIR"
```

To observe a running task after reconnecting:

```bash
tmux attach -t <session-name>
# detach without stopping: Ctrl-b, then d
```

### 2.3 Completion check

An agent must not call a task complete merely because tmux started. It must inspect `<LOG_DIR>/metadata.txt`, the artifact files, and `<LOG_DIR>/terminal.log`; it must report the session name and exit code using the reporting template in Section 7.

---

## 3. Candidate A independent rebuild implementation (replaces historical recovery as the main path)

**Goal:** Reproduce the historical `v_temp2_cga_ls_cls` architecture in a new, independently governed experiment package. This is not a restoration of the historical score; it is a clean, test-blind rebuild whose results may legitimately differ.

### R0. Register the rebuild before changing code or consuming GPU

**Create:**

- `research_os/candidate_a_rebuild_protocol.md`
- `research_os/candidate_a_rebuild_target_result_contract.md`
- `research_os/candidate_a_rebuild_hypothesis.md`
- `experiments/registry/EXP-20260729-ESCA-F0-S42-CANDIDATEA-REBUILD-SMOKE.yaml`

**Contract must freeze:**

```text
evidence_class: independent_rebuild
primary_dataset: TCGA-ESCA Direct
primary_splits: splits/TCGA-ESCA/fold_0.csv ... fold_4.csv
initial_seed: 42
primary_architecture: historical v_temp2_cga_ls_cls
historical_source_commit: 72a5bbfe3e0ebde4742c60e2a3244d31ec015763
feature_root: data/TCGA-ESCA/features
initial_compute_scope: source manifest + tests + legacy replay + one validation-only fold-0 smoke
forbidden_before_later_approval: five-fold training, external baselines, ablations, test inference, paper claims
```

**Frozen historical architecture target:**

```text
epochs: 100
num_subbags: 10
mask_ratio: 0.3
AHGR: enabled
CGA + learnable CLS: enabled
label_smoothing: 0.05
AHGR alpha/beta: 0.5 / 0.3
AHGR range: [0.5, 2.0]
AHGR temperature: 2.0
group auxiliary loss: 0.01
entropy regularization: 0.0
optimizer: AdamW (lr=1e-4, weight_decay=1e-5)
scheduler: cosine annealing
```

**Frozen clean protocol changes:**

- Trainer input contains only `train` and `val` rows.
- Checkpoint selection is validation-only: maximize AUROC, then AUPRC, then minimize NLL, then Brier, then select the earliest tied epoch.
- No test loader, test H5, test metric, test prediction, or test path may enter the trainer process.
- Grouping is recomputed deterministically; legacy `.pkl` caches are forbidden.
- Every result has a fresh run ID; no legacy score is a target or acceptance threshold.

**Pass criteria:** the documents explicitly state `exploratory / no paper claim authorized`; they identify a new protocol ID and do not overwrite the old Candidate A or Candidate E contracts.

---

### R1. Vendor and freeze the historical architecture source

**Create:**

```text
CandidateA_Rebuild/
  vendor/ahgr_72a5bbf/code/
  configs/historical_v_temp2_cga_ls_cls.yaml
  provenance.py
  README.md
```

**Source of truth:**

```text
.claude/worktrees/agent-a09c61b0ec7e36713/code/
commit 72a5bbfe3e0ebde4742c60e2a3244d31ec015763
```

**Copy as immutable source reference:** `models/`, `ours_models/`, `datasets/`, `utils/`, required local Mamba modules, and the exact historical config. Exclude `__pycache__`, cached groups, generated logs, and old result outputs.

**Create:**

- `CandidateA_Rebuild/vendor/ahgr_72a5bbf/SOURCE_MANIFEST.tsv`
- `CandidateA_Rebuild/vendor/ahgr_72a5bbf/CHECKSUMS.sha256`
- `CandidateA_Rebuild/vendor/ahgr_72a5bbf/SOURCE_IDENTITY.md`

**Required identity fields:** historical worktree path, commit, branch, original code-relative paths, file size, SHA-256, vendor-tree hash, excluded patterns, and explicit warning that `run_ours.py`/`core_ours.py` are historical reference only.

**Pass criteria:** source manifest/checksums validate; the vendor tree matches historical source exactly for every included file; current `Meta_Ours` is not copied or imported.

---

### R2. Implement a fresh test-blind Candidate A runner and contract tests

**Create:**

```text
CandidateA_Rebuild/
  train_candidate_a_fold.py
  predict_candidate_a_fold.py
  provenance.py
  configs/gmmamba_core.yaml
  configs/ahgr_full.yaml
  configs/ablations/
  tests/test_candidate_a_rebuild_contract.py
scripts/run/run_candidate_a_rebuild.sh
scripts/run/run_candidate_a_test_inference.sh
```

#### R2a. `train_candidate_a_fold.py` requirements

The trainer must:

1. Accept only a pre-staged `train` + `val` CSV. Reject any `test` row, test column, wide split format, or path outside the allowed feature root before opening H5 files.
2. Record the SHA-256 of the full protected split, staged redacted split, resolved config, vendor tree, runner source, selected feature manifest, and environment.
3. Resolve features only beneath `data/TCGA-ESCA/features`, using a checked slide ID or H5 basename. Reject stale `/data/...`, nonexistent, duplicate, and outside-root paths.
4. Generate a selected-feature manifest containing H5 name, byte size, SHA-256, feature dimension, and coordinate availability.
5. Recompute grouping directly from H5 coordinates using deterministic KMeans/grouping parameters. Never read/write `<feature>_<num_subbags>.pkl`.
6. Instantiate historical IMM, CSS, classifier, AHGR, and CGA+CLS modules from the vendored source directly with `.to(device)`. Do not call the legacy CUDA-forcing factory or historical training runner.
7. Use only train/validation data; calculate validation metrics each epoch; apply the frozen selection rule; write a sealed `selection.json` before test inference can be possible.
8. Write atomically; fail when output exists; allow resume only when source/config/split/feature/vendor hashes are identical.
9. Emit canonical validation predictions with at least:

```text
run_id,protocol_id,evidence_class,dataset,fold,seed,variant,split,
slide_id,patient_id,label,pred,prob_0,prob_1,
checkpoint_sha256,split_sha256,config_sha256
```

#### R2b. `predict_candidate_a_fold.py` requirements

The only allowed test-access program. It must require:

- explicit authorization file;
- sealed selected checkpoint and selection record;
- exact source/vendor/split/config/feature/checkpoint/run-ID hash matches;
- a one-time transactional `test_access_audit.json`;
- canonical predictions and recomputed test metrics;
- refusal if test output/audit already exists or authorization is incomplete.

#### R2c. Provenance output contract

Every fresh run directory must be unique:

```text
results/CandidateA_Rebuild/<run-id>/
  status.json
  resolved_config.json
  source_manifest.json
  input_manifest.json
  command.txt
  environment.json
  git_state.txt
  train.log
  history.tsv
  best.ckpt
  last.ckpt
  val_predictions.csv
  val_metrics.json
  selection.json
  manifest.tsv
  checksums.sha256
```

After separately authorized test inference, append only:

```text
test_predictions.csv
test_metrics.json
test_access_audit.json
```

#### R2d. Mandatory tests

Run inside tmux:

- existing `reports/analyses/tests/test_candidate_a.py`;
- new contract tests proving vendor identity, no `Meta_Ours` import, rejection of full/test splits before H5 access, patient separation, stale-path rejection, no cache usage, feature/source/config/split hash drift rejection, output collision rejection, checkpoint-resume identity enforcement, and validation prediction schema compatibility with `candidate_a_core.py`.

**Pass criteria:** all tests pass; no test path is opened by trainer; all expected provenance outputs/checksums validate. A failed test blocks GPU smoke.

---

### R3. Forensic replay and validation-only fold-0 smoke

#### R3a. Legacy checkpoint replay

**Purpose:** establish historical artifact coherence only, not recover historical paper evidence.

In `results/CandidateA_Rebuild/legacy_replay/<run-id>/`, use vendored code to load historical fold-0 checkpoint and compare re-inferred predictions to the worktree prediction sidecar. Record exact slide membership, label agreement, probability tolerance, metric agreement, runtime environment, and unresolved leakage/provenance limitations.

**Create:** `reports/audits/CANDIDATE_A_LEGACY_REPLAY_AUDIT_20260729.md`

A pass is labelled `LEGACY_REPLAY_COHERENT / NOT_PAPER_EVIDENCE`. A failure blocks any claim that the historical architecture was faithfully reconstructed.

#### R3b. Fresh validation-only fold-0 smoke

**Explicit user approval required before GPU launch.** Start one new detached tmux session:

```text
candidate-a-esca-f0-smoke-<timestamp>
```

Use only a staged redacted `fold_0_train_val.csv`, a unique run ID, one explicit GPU assignment, and `results/CandidateA_Rebuild/` output. Initial smoke may be short and is operational only; it must not claim or inspect test performance.

**Required smoke success criteria:**

- no test CSV/H5/loader/path access;
- forward/backward and validation metrics complete without NaN/Inf;
- deterministic group construction;
- canonical validation predictions pass `candidate_a_core.py` validation/membership checks;
- selection record is complete;
- manifest/checksum validation succeeds;
- an interruption/resume rehearsal rejects mismatched hashes and resumes only the identical run.

**Create:** `reports/audits/CANDIDATE_A_REBUILD_SMOKE_AUDIT_20260729.md`

**Stop condition:** do not begin fold-0 matched comparison, five-fold, ablations, external baselines, or test inference until the smoke audit passes and the user grants a new approval.

---

### R4. Future work only — do not start without a new explicit user approval

After R3 smoke passes, a later protocol can be proposed for approval:

1. matched validation-only fold-0 `GMMamba-core` vs full Ours-GMMamba;
2. five-fold ESCA fresh arms: GMMamba core, GMMamba+LS, GMMamba+CGA+CLS, GMMamba+AHGR, full CGA+CLS+AHGR+LS;
3. fresh external baseline adapters only after each passes contract readiness;
4. separately authorized, one-time test inference after all checkpoints are sealed;
5. exact 156-patient OOF coverage, population fold SD, validation-fitted temperature scaling, selective metrics, paired patient/fold bootstrap, full failure reporting;
6. a fresh adequacy decision and evidence freeze.

No legacy baseline/Ours score may be pooled with independent-rebuild outputs.

---

## 4. Required reading for every agent

Before claiming a task complete, read the relevant source artifacts:

- `research_os/project_state.md`
- `research_os/hypothesis_registry.md`
- `research_os/research_direction.md`
- `research_os/result_adequacy_report.md`
- `research_os/claim-evidence-table.md`
- `research_os/evidence_ledger.md`
- `reports/analyses/candidate_a/` and `reports/analyses/candidate_a_manifest.yaml`
- `reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md`
- `reports/audits/GRACE_MIL_Q1_READINESS_AUDIT_V2.md`
- `prior_art_competition_table.md`, `novelty_risk_report.md`, and `sota_baseline_table.md`

Additional required protocol documents:

- `.claude/research-os/13_ANTI_HALLUCINATION_RULES.md`
- `.claude/research-os/18_EVIDENCE_LEDGER.md`
- `.claude/research-os/27_RESULT_ADEQUACY_GATE.md`

---

## 5. Legacy Candidate A audit closure (parallel-safe, no compute)

The historical Phase A work is no longer a path to Evidence Freeze because the primary root Ours artifacts are missing. These tasks now close/document the legacy record; they must not be treated as prerequisites that can authorize a paper.

Tasks must be completed in sequence within a rebuild gate unless explicitly marked parallel-safe. Each task produces a named auditable artifact; do not merely report a conversational conclusion.

### Phase A — Candidate A provenance reconciliation

#### A1. Build an immutable Candidate A inventory

**Goal:** Establish exactly which raw predictions, sidecars, result tables, scripts, and reports contribute to the Candidate A numbers.

**Read:**
- `reports/analyses/candidate_a/`
- `reports/analyses/candidate_a_manifest.yaml`
- `research_os/result_adequacy_report.md`
- `reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md`

**Create:** `reports/audits/CANDIDATE_A_PROVENANCE_INVENTORY_20260729.tsv`

**Required columns:**

```text
claim_or_table_cell | dataset | fold | method | metric | reported_value | raw_prediction_path | metric_source_path | config_or_command_path | split_path | split_sha256 | prediction_sha256 | code_commit | protocol_label | status | discrepancy_note
```

**Pass criteria:**
- Every number proposed for a Candidate A paper table is represented.
- Every table cell points to a raw prediction file or is explicitly `MISSING`.
- Dataset, fold, model variant, and evaluation split are explicit.
- No values are copied from a prose report without an underlying data artifact.

**Stop condition:** If raw predictions or required provenance are missing for a central result, mark it `MISSING`; do not reconstruct or estimate the value.

---

#### A2. Verify patient-level OOF coverage and split integrity

**Goal:** Confirm the Candidate A ESCA results represent exactly one held-out prediction per eligible slide/patient under the stated 5-fold protocol.

**Inputs:** Inventory from A1, `splits/`, raw Candidate A predictions.

**Create:**
- `reports/audits/CANDIDATE_A_OOF_COVERAGE_AUDIT_20260729.csv`
- `reports/audits/CANDIDATE_A_SPLIT_INTEGRITY_AUDIT_20260729.md`

**Checks:**
- One prediction per OOF unit per method; quantify duplicates and omissions.
- No train/validation/test overlap at the patient level.
- Fold assignment agrees with the protected split files.
- Class counts and total row count match the declared cohort.
- State whether ESCA is slide-level or patient-level; never conflate them.

**Pass criteria:**
- Exact coverage is established and all exceptions are documented.
- Any leakage, duplicated OOF rows, or mismatched cohort count is a blocker.

---

#### A3. Replay all Candidate A aggregate metrics from raw predictions

**Goal:** Recompute every primary Candidate A result rather than trusting an old report.

**Create:**
- `reports/analyses/candidate_a/replay_metrics_20260729.tsv`
- `reports/audits/CANDIDATE_A_REPLAY_AUDIT_20260729.md`

**Recompute at minimum:**
- Accuracy, AUROC, AUPRC, NLL, Brier, ECE10.
- Per-fold metrics and pooled OOF metrics.
- Population standard deviation across the five folds (`ddof=0`) when fold-level values are comparable.
- Pairwise deltas of Ours-GMMamba against every reproduced baseline.

**Pass criteria:**
- Replayed values agree with the cited Candidate A report within an explicitly defined numerical tolerance (recommended absolute tolerance `1e-6` for deterministic metric code).
- Any non-matching metric is retained in a discrepancy table and blocks the corresponding claim.

**Prohibited:** changing predictions, dropping awkward folds, changing thresholds/bins after seeing the result, or silently replacing report values.

---

#### A4. Audit checkpoint/config/code provenance

**Goal:** Determine whether each Candidate A result can be reproduced from a sufficiently precise run definition.

**Create:** `reports/audits/CANDIDATE_A_REPRODUCIBILITY_AUDIT_20260729.md`

**For each required run, record:**
- run directory and command;
- config hash and code commit/hash;
- backbone and all enabled modules;
- feature extractor and feature source;
- split hash;
- checkpoint selection rule;
- evaluation script/version;
- known gaps.

**Pass criteria:**
- Every primary result is classified `REPLAY_VERIFIED`, `VERIFIABLE_WITH_GAP`, or `UNVERIFIABLE`.
- Only `REPLAY_VERIFIED` evidence may later support a positive paper claim.

---

### Phase B — Claim scope and negative evidence

#### B1. Create a claim-to-evidence map

**Goal:** Make every allowed Candidate A claim traceable before drafting.

**Create:** `research_os/result_to_claim_map.md`

**Required chain per candidate claim:**

```text
results.tsv row or audited source → evidence_ledger ID → claim-evidence-table row → manuscript location (later)
```

**Include three statuses:**
- `ALLOWED_IF_FROZEN`
- `DIAGNOSTIC_ONLY`
- `FORBIDDEN`

**Expected initial framing:**
- ESCA Ours-GMMamba results: `ALLOWED_IF_FROZEN`, subject to A1--A4.
- Lung: `DIAGNOSTIC_ONLY` or stress-test evidence unless fully reconciled and supportive.
- GRACE: `DIAGNOSTIC_ONLY`; no superiority claim.
- Candidate E legacy and current lower-case campaign: `FORBIDDEN` for Candidate A claims.

**Pass criteria:** no positive claim lacks a source/result/evidence link.

---

#### B2. Reconcile the Candidate A adequacy-state conflict

**Goal:** Explain and resolve the contradiction between the historical `DECISION_A` report and `project_state.md`, which currently marks Candidate A as a protected unresolved evidence state.

**Create:** `research_os/CANDIDATE_A_STATE_RECONCILIATION_20260729.md`

**Must answer:**
1. Which historical adequacy decision is being evaluated?
2. Which artifacts were available when that decision was made?
3. Are the raw artifacts still present and replayable?
4. Which claims survive the current provenance audit?
5. Is Candidate A authorized for Evidence Freeze, needs limited reconciliation, or must return to experiments?

**Pass criteria:** an explicit decision category with links to A1--A4. No vague “looks good” conclusion.

---

#### B3. Write a bounded limitations and negative-evidence register

**Goal:** Prevent selective reporting.

**Create:** `reports/audits/CANDIDATE_A_LIMITATIONS_AND_NEGATIVE_EVIDENCE_20260729.md`

**Include:**
- TCGA-Lung mixed/stress-test behavior;
- GRACE ranking/AUPRC failures;
- protocol differences across result families;
- lack of external validation, if applicable;
- feature extractor limitations;
- any missing raw provenance from A1--A4.

**Pass criteria:** every important failure/mixed result has a source path and is stated as a limitation or excluded claim.

---

### Phase C — Literature, novelty, and venue readiness

#### C1. Build a verified literature matrix

**Goal:** Replace incomplete novelty support with a verified, source-backed literature record.

**Create:**
- `literature_list.md`
- `literature-matrix.md`

**Minimum scope:** at least 10 verified papers, emphasizing:
- WSI MIL architecture/benchmark studies;
- calibration in medical imaging and computational pathology;
- selective classification, abstention, uncertainty, and risk--coverage;
- temperature scaling and calibration controls;
- related protocol/reproducibility work.

**Rules:** use verified PDFs, paper-qa, DOI/DBLP/OpenAlex, or user-provided BibTeX. Do not populate from memory.

**Pass criteria:** each row includes source verification and a limitation/gap column.

---

#### C2. Refresh prior-art and novelty risk

**Goal:** Decide whether the Candidate A framing is technically differentiated enough.

**Update only after C1:**
- `prior_art_competition_table.md`
- `novelty_risk_report.md`
- `sota_baseline_table.md`

**Proposed Candidate A framing to test, not assume:**

> Protocol-separated reliability and selective-prediction evaluation of WSI MIL, with a clearly delimited pre-GRACE Ours-GMMamba case study and explicit negative/stress-test evidence.

**Pass criteria:**
- Closest prior work is identified and read.
- The report states a specific difference or declares the framing non-novel.
- Published benchmark values remain `TODO_SOTA_NEEDED` unless protocols are genuinely comparable.

---

#### C3. Select a venue only after evidence reconciliation

**Create:** `venue_target.md`

**Decision rule:**
- Consider **CMIG / IEEE JBHI** only if Candidate A provenance, OOF replay, claim mapping, and novelty review pass.
- Do not select IEEE TMI or a MICCAI main-track target unless there is stronger novelty and broader independent/external validation.
- If Candidate A remains ESCA-primary with limitations, consider an analysis-focused lower-risk venue or workshop as the fallback.

**Pass criteria:** venue page limit, review model, evidence expectations, deadline, and fallback criteria are explicit.

---

### Phase D — Formal readiness decision

#### D1. Backfill only validated Candidate A results into the canonical ledger

**Condition:** Execute only after A1--A4 pass for a result.

**Update:**
- `research_os/results.tsv`
- `research_os/evidence_ledger.md`
- `research_os/claim-evidence-table.md`

**Rules:**
- Append-only result logging.
- Include full commit hash, protocol label, source file, status, and reproducibility classification.
- Never backfill a result classified `UNVERIFIABLE`, `DIAGNOSTIC_ONLY`, failed, or mixed as a positive claim.

---

#### D2. Re-run the Result Adequacy Gate for Candidate A

**Inputs:** completed A1--A4, B1--B3, C1--C3, and validated ledger rows.

**Create/update:**
- `research_os/result_adequacy_report.md` (preserve the old Candidate A report as historical; do not overwrite it silently)
- `research_os/decision_log.md`
- `research_os/project_state.md`

**Allowed decisions:**
- `A`: evidence can proceed to Evidence Freeze.
- `B/D`: evidence is promising but needs a bounded new experiment plan.
- `C`: novelty threat requires differentiation.
- `E`: analysis/negative-result framing only.
- `F/G`: do not write paper prose; return to earlier research stages or pivot.

**Pass criteria for paper drafting:** only an explicit, current **Decision A**, all claims mapped, and `evidence_freeze_status: frozen`.

---

## 6. Candidate E / Label-Smoothing corrective audit (no new compute)

Candidate E is a separate exploratory branch. The objective of this phase is to preserve and classify the current artifacts accurately, correct unsafe paper-draft usage, and define the exact evidence needed before any later compute request. This phase authorizes **auditing only**. Launch all audit/replay/report-generation work in tmux according to Section 2.

### E1. Freeze and classify the completed Focal v2 proxy

**Current artifact:** `results/CandidateE_v2/focal_esca_fold0/`  
**Recorded run:** `TRC-CAL-E-001`, `proxy_a`, `FOCAL`, TCGA-ESCA fold 0, seed 42.  
**Observed result:** finished 2026-07-29 with `status: INCONCLUSIVE`; selected validation epoch 0; `baseline_metrics: null`; 92 train / 33 validation; no test output expected.

**Create:** `research_os/CANDIDATE_E_V2_FOCAL_PROXY_NOTE_20260729.md`

**Required audit:**
1. Inventory and hash `status.json`, `proxy_metrics.json`, `config.yaml`, `command.txt`, environment, feature/split manifests, checkpoints, `history.tsv`, `val_predictions.csv`, `train.log`, `manifest.tsv`, and `checksums.sha256`.
2. Verify that every input split row is train/validation only and no test prediction/audit file exists in this run directory.
3. Compare the actual run against `research_os/candidate_e_target_result_contract.md`:
   - Focal is a required calibration control but is not one of the original minimum CE/LS/ENT/MARGIN/FULL proxy arms;
   - proxy budget in the contract is 15 epochs, but the artifact records 50 epochs;
   - no matched CE baseline metrics were supplied;
   - therefore no proxy comparison/pass decision is valid.
4. State the exact classification: `INCONCLUSIVE / NOT COMPARABLE / NOT PAPER EVIDENCE`.
5. List required prerequisites for any future registered comparison, but **do not launch it**: a matched true-CE v2 baseline, same split/seed/budget/code/checkpoint rule, declared control role, and approval before compute.

**Pass criteria:** audit note is complete and makes no positive Focal or LS claim.

---

### E2. Audit and invalidate the pseudo epsilon-ablation figure

**Source files:**
- `scripts/run_epsilon_ablation.py`
- `results/candidate_e/ablation_epsilon/epsilon_ablation.json`
- `paper_candidate_e/figures/epsilon_ablation.{png,pdf}`
- corresponding epsilon text in `paper_candidate_e/main.tex`

**Create:** `reports/audits/CANDIDATE_E_EPSILON_ABLATION_AUDIT_20260729.md`

**Required findings to verify and record:**
1. The script reads existing CE/LS predictions rather than training independent models at every epsilon.
2. For most epsilon values it constructs probabilities using interpolation/smoothing, including the expression:

```python
p_smoothed = (1 - eps) * p_ce + eps * 0.5
```

3. It therefore is not a train-time epsilon sensitivity experiment.
4. The JSON itself does not support the manuscript sentence that epsilon 0.05 is optimal: epsilon 0.00 has the lowest NLL; epsilon 0.01 has the lowest Brier; epsilon 0.10 has lower NLL/Brier and higher AUROC than epsilon 0.05 in the generated file.
5. The artifact must be labelled `POST_HOC_DIAGNOSTIC_ONLY / FORBIDDEN_FOR_TRAIN_TIME_ABLATION_CLAIM`.

**Pass criteria:** the audit explicitly forbids use of this figure and values in paper claims. Do not delete or regenerate the figure/data.

---

### E3. Audit the Focal table and Candidate E manuscript draft

**Goal:** Create a claim-level correction register without drafting new paper prose.

**Create:** `reports/audits/CANDIDATE_E_MANUSCRIPT_EVIDENCE_AUDIT_20260729.md`

**Cover at minimum:**
- `paper_candidate_e/main.tex` abstract and contribution claims;
- pooled ESCA/Lung table and bootstrap interpretation;
- Temperature Scaling table;
- multi-backbone table/claim;
- Focal table;
- epsilon figure and caption;
- selective prediction claims;
- domain-shift/clinical claims;
- bibliography key mismatch `liu22devil` vs. `liu2022devil`.

**For every audited claim/table/figure, record:**

```text
location | current assertion | designated source artifact | protocol/split | evidence status | discrepancy | required correction action
```

**Minimum classifications expected from current evidence:**
- Focal table: invalid mixed-protocol comparison; CE/LS and Focal are not currently matched.
- Epsilon figure: pseudo-ablation; forbidden as train-time evidence.
- Multi-backbone: verified JSON covers three backbones; results are not consistent across them; no four-backbone generalization claim.
- Candidate E full ESCA/Lung: governance-conflicted; lower-case result campaign cannot become positive paper evidence without a fresh approved evidence chain.
- Lung: incomplete test-audit/authorization provenance and mixed/failing LS folds.
- Temperature scaling: raw LS does not consistently dominate CE+TS.
- `main.tex`: retain only as an unsafe internal draft; do not compile/polish it as a submission manuscript in this task plan.

**Pass criteria:** every numerical or scientific assertion is classified `FORBIDDEN`, `DIAGNOSTIC_ONLY`, or `REQUIRES_NEW_VALID_EVIDENCE`; no prose rewriting is performed.

---

### E4. Candidate E future-compute decision record

**Create:** `research_os/CANDIDATE_E_NEXT_COMPUTE_DECISION_20260729.md`

This is a planning-only decision record. It must choose exactly one of the following based on E1--E3:

- `HOLD_CANDIDATE_E`: preserve branch; no more compute until Candidate A is reconciled.
- `RESTART_REGISTERED_PROXY`: only if the user later explicitly approves a new bounded v2 plan. The plan must begin with matched CE and the exact registered 15-epoch validation-only proxy, then use a fixed comparator and independent fold-1 replication only after Proxy-A passes.
- `ABANDON_CANDIDATE_E_METHOD_PAPER`: retain artifacts as diagnostic provenance and stop treating it as a paper direction.

**Do not choose `RESTART_REGISTERED_PROXY` as authorization.** It only specifies prerequisites for a future explicit user decision.

---

## 7. Final completion checklist for the research lead

### Rebuild readiness — required before any fresh Candidate A GPU smoke

```text
[ ] R0 New Candidate A rebuild hypothesis, protocol, TRC, and smoke registry exist and explicitly limit scope.
[ ] R1 Historical vendor source is checksummed and immutable; current Meta_Ours is not used.
[ ] R2 Fresh test-blind trainer, separate predictor, launcher, and provenance contract are implemented.
[ ] R2 Contract/unit tests pass in tmux; trainer rejects test data before H5 access.
[ ] R3a Legacy replay is labelled coherence-only, not paper evidence.
[ ] User explicitly approves the R3b validation-only GPU smoke.
```

### Paper readiness — required after a successful fresh full program

```text
[ ] R3b Fresh validation-only fold-0 smoke passes, including resume and no-test-access checks.
[ ] User explicitly approves R4 controlled comparison/full program and later separately approves test release.
[ ] Fresh matched 5-fold OOF arms, ablations, and clean baseline adapters complete.
[ ] Exact OOF coverage, metrics, calibration, selective analysis, and uncertainty checks pass.
[ ] Legacy Candidate A evidence remains clearly separated from independent-rebuild evidence.
[ ] B1 Every candidate claim has a result-to-evidence map.
[ ] B2 Candidate A current state reconciliation explicitly records the rebuild evidence status.
[ ] B3 Lung/GRACE/other negative evidence is retained and reported honestly.
[ ] C1 Literature list and literature matrix are source-verified.
[ ] C2 Prior-art and novelty risk are updated from verified sources.
[ ] C3 Venue target and fallback are defined.
[ ] D1 Only validated independent-rebuild results are backfilled into canonical ledgers.
[ ] D2 A current Result Adequacy Gate returns Decision A.
[ ] Evidence freeze is recorded as FROZEN.
[ ] E1 Focal v2 proxy audit labels the result accurately and preserves all provenance.
[ ] E2 Pseudo epsilon-ablation audit is complete; it is excluded from train-time claims.
[ ] E3 Candidate E manuscript evidence audit classifies every current claim/table/figure.
[ ] E4 Candidate E future-compute decision is recorded; no compute is started by that record.
[ ] Only then: architecture, drafting, figures, and paper polishing may begin for a Candidate A independent-rebuild paper.
```

---

## 8. Reporting format for delegated agents

Every agent must return this exact compact summary after its assigned task:

```markdown
## Task ID: <A1--E1>

**Status:** PASS | PARTIAL | BLOCKED | FAIL
**tmux session / log / exit code:**
- session: <name or N/A for read-only inspection>
- log directory: <absolute path or N/A>
- exit code: <integer or N/A>

**Artifacts created/updated:**
- <path>

**Evidence checked:**
- <path and key line/table/result>

**Findings:**
- <factual bullet list>

**Discrepancies or blockers:**
- <none, or explicit path/value mismatch>

**Next safe action:**
- <one concrete action>
```

A task marked `PARTIAL`, `BLOCKED`, or `FAIL` must never be converted into a positive paper claim.
