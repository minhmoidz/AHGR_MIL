# AGENT PROMPT: Candidate A Independent Rebuild (R0–R3a)

## Mission
Execute the Candidate A independent rebuild protocol (R0 through R3a) as defined in `research_os/CANDIDATE_A_COMPLETION_TASKS.md`. This is the **only viable path to a Q1 paper** (CMIG / IEEE JBHI).

**DO NOT** proceed to R3b (GPU smoke) or R4 (full 5-fold) without explicit user approval after R3a passes.

---

## Context Files (READ FIRST)

| File | Purpose |
|------|---------|
| `research_os/CANDIDATE_A_COMPLETION_TASKS.md` | **Canonical task list** — Sections R0, R1, R2, R3a are your scope |
| `research_os/result_adequacy_report.md` | Current decision: `DECISION_D / FREEZE_REJECTED` |
| `research_os/research_direction.md` | Active direction: protocol-aware reliability analysis |
| `research_os/hypothesis_registry.md` | HYP-RELIABILITY-001 is ACTIVE |
| `.claude/worktrees/agent-a09c61b0ec7e36713/code/` | **Historical source** (commit `72a5bbfe`) |
| `CANDIDATE_A_Q1_RESEARCH_PLAN.md` | This research plan summary |

---

## Execution Protocol (MANDATORY)

### TMUX Session Rules
Every task that runs scripts **MUST** run in a new detached tmux session:
```bash
TASK_ID="R0"  # or R1, R2, R3a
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
printf 'command=<YOUR_COMMAND_HERE>\n' | tee -a "$LOG_DIR/metadata.txt"
set +e
<YOUR_COMMAND_HERE> 2>&1 | tee "$LOG_DIR/terminal.log"
status=${PIPESTATUS[0]}
set -e
printf 'finished_at=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$status" | tee -a "$LOG_DIR/metadata.txt"
printf 'Task finished. Review %s before closing this tmux session.\n' "$LOG_DIR"
exec bash
RUNNER
chmod +x "$LOG_DIR/runner.sh"
tmux new-session -d -s "$SESSION" "LOG_DIR='$LOG_DIR' bash '$LOG_DIR/runner.sh'"
```

### Non-Negotiable Safeguards (from CANDIDATE_A_COMPLETION_TASKS.md §1)
1. **No paper prose** until Evidence Freeze passes
2. **Protected paths** — never edit: `data/`, `splits/`, `Meta_Ours/`, `GMMamba/`, `MambaMIL/`, `TransMIL/`, `ACMIL/`, `DSMIL/`, `IBMIL/`, archives, `results/CandidateE_v2/`
3. **No test data in trainer** — ever
4. **No legacy score targeting** — fresh rebuild must not match historical numbers
5. **New namespace** — all outputs to `results/CandidateA_Rebuild/<run-id>/` with `evidence_class: independent_rebuild`
6. **Historical worktree is READ-ONLY** — do not modify `.claude/worktrees/agent-a09c61b0ec7e36713/`

---

## Task Breakdown

### R0: Registration & Protocol Freeze (No Compute)
**Deliverables to create:**
1. `research_os/candidate_a_rebuild_protocol.md`
2. `research_os/candidate_a_rebuild_target_result_contract.md`
3. `research_os/candidate_a_rebuild_hypothesis.md`
4. `experiments/registry/EXP-20260729-ESCA-F0-S42-CANDIDATEA-REBUILD-SMOKE.yaml`

**Contract must freeze:**
```yaml
evidence_class: independent_rebuild
primary_dataset: TCGA-ESCA Direct
primary_splits: splits/TCGA-ESCA/fold_0.csv ... fold_4.csv
initial_seed: 42
primary_architecture: historical v_temp2_cga_ls_cls
historical_source_commit: 72a5bbfe3e0ebde4742c60e2a3244d31ec015763
feature_root: data/TCGA-ESCA/features
initial_compute_scope: source manifest + tests + legacy replay + one validation-only fold-0 smoke
forbidden_before_later_approval:
  - five-fold training
  - external baselines
  - ablations
  - test inference
  - paper claims
```

**Pass criteria:** Documents explicitly state `exploratory / no paper claim authorized`; new protocol ID; don't overwrite old contracts.

---

### R1: Vendor Historical Source (No Compute)
**Create directory structure:**
```
CandidateA_Rebuild/
  vendor/ahgr_72a5bbf/
    code/           # Copied from .claude/worktrees/agent-a09c61b0ec7e36713/code/
    SOURCE_MANIFEST.tsv
    CHECKSUMS.sha256
    SOURCE_IDENTITY.md
  configs/
    historical_v_temp2_cga_ls_cls.yaml
  provenance.py
  README.md
```

**Source of truth:** `.claude/worktrees/agent-a09c61b0ec7e36713/code/` at commit `72a5bbfe3e0ebde4742c60e2a3244d31ec015763`

**Copy (immutable):** `models/`, `ours_models/`, `datasets/`, `utils/`, `mamba/`, `configs/`
**Exclude:** `__pycache__`, cached groups, logs, old results

**Required identity fields in SOURCE_IDENTITY.md:**
- Historical worktree path
- Commit hash
- Branch
- Original code-relative paths
- File size, SHA-256
- Vendor-tree hash
- Excluded patterns
- Explicit warning: `run_ours.py`/`core_ours.py` are historical reference only

**Pass criteria:** Manifest/checksums validate; vendor tree matches historical source exactly; `Meta_Ours` NOT copied.

---

### R2: Fresh Test-Blind Runner & Contract Tests (Code + Tests)

#### R2a: `train_candidate_a_fold.py`
**Requirements:**
1. Accept ONLY pre-staged `train` + `val` CSV; reject any `test` row before H5 access
2. Record SHA-256 of: full protected split, staged redacted split, resolved config, vendor tree, runner source, feature manifest, environment
3. Resolve features ONLY under `data/TCGA-ESCA/features` using checked slide ID/H5 basename
4. Generate selected-feature manifest: H5 name, byte size, SHA-256, feature dim, coordinate availability
5. Recompute grouping from H5 coords (deterministic KMeans); NEVER read/write `.pkl` caches
6. Instantiate IMM, CSS, classifier, AHGR, CGA+CLS from vendored source directly with `.to(device)`
7. Train/val only; val metrics each epoch; frozen selection rule; write sealed `selection.json`
8. Atomic writes; fail if output exists; resume only on identical hashes
9. Canonical val predictions schema:
```
run_id,protocol_id,evidence_class,dataset,fold,seed,variant,split,
slide_id,patient_id,label,pred,prob_0,prob_1,
checkpoint_sha256,split_sha256,config_sha256
```

#### R2b: `predict_candidate_a_fold.py` (Only test-access program)
- Requires explicit authorization file
- Requires sealed checkpoint + selection record
- Exact hash matches (source/vendor/split/config/feature/checkpoint/run-ID)
- One-time transactional `test_access_audit.json`
- Refuse if test output/audit exists or auth incomplete

#### R2c: Provenance Output Contract
```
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

#### R2d: Mandatory Tests (RUN IN TMUX)
- Existing: `reports/analyses/tests/test_candidate_a.py`
- New contract tests proving:
  - Vendor identity
  - No `Meta_Ours` import
  - Rejection of full/test splits before H5 access
  - Patient separation
  - Stale-path rejection
  - No cache usage
  - Feature/source/config/split hash drift rejection
  - Output collision rejection
  - Checkpoint-resume identity enforcement
  - Val prediction schema compatibility with `candidate_a_core.py`

**Pass criteria:** All tests pass; no test path opened by trainer; all provenance outputs/checksums validate. **Failed test blocks GPU smoke.**

---

### R3a: Forensic Legacy Replay (No GPU)
**Purpose:** Establish historical artifact coherence ONLY — not paper evidence.

**In:** `results/CandidateA_Rebuild/legacy_replay/<run-id>/`
- Use vendored code to load historical fold-0 checkpoint
- Re-infer predictions, compare to worktree prediction sidecar
- Record: slide membership, label agreement, probability tolerance, metric agreement, runtime env, unresolved leakage/provenance limitations

**Create:** `reports/audits/CANDIDATE_A_LEGACY_REPLAY_AUDIT_20260729.md`

**Pass label:** `LEGACY_REPLAY_COHERENT / NOT_PAPER_EVIDENCE`
**Failure blocks:** Any claim that historical architecture was faithfully reconstructed.

---

## Reporting Format (REQUIRED)

After each task, return this exact summary:

```markdown
## Task ID: <R0|R1|R2|R3a>

**Status:** PASS | PARTIAL | BLOCKED | FAIL
**tmux session / log / exit code:**
- session: <name or N/A>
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

---

## Execution Order

1. **R0** → Create 4 registration documents
2. **R1** → Vendor source + manifests/checksums
3. **R2** → Implement runner + predictor + config + tests
4. **R2d** → Run ALL tests in tmux (MUST PASS)
5. **R3a** → Legacy replay audit in tmux

**STOP after R3a.** Do not proceed to R3b (GPU smoke) without explicit user approval.

---

## Key Technical Details (from Historical Source)

### Architecture Config (`configs/v_temp2_cga_ls_cls.yaml`):
```yaml
seed: 42
epoch: 100
num_subbags: 10
mask_ratio: 0.3
num_workers: 8
use_hard_group_reweight: true
use_contrastive_reweight: false
use_cross_group_attn: true
use_cga_cls: true
reweight_alpha: 0.5
reweight_beta: 0.3
reweight_min: 0.5
reweight_max: 2.0
reweight_temperature: 2.0
group_entropy_weight: 0.01
label_smoothing: 0.05
entropy_reg_weight: 0.0
```

### Core Modules:
- **AHGRModule** (`ours_models/AHGR_module.py`): Entropy-based reweighting, alpha=0.5, beta=0.3, temp=2.0, range [0.5, 2.0]
- **CrossGroupAttentionWithCLS** (`ours_models/cross_group_attention.py`): Multi-head attention (4 heads) + learnable CLS token
- **Training** (`core_ours.py`): AdamW lr=1e-4, wd=1e-5, cosine annealing, group entropy weight=0.01
- **Selection rule** (`run_ours.py`): Best val AUROC after epoch 5, patience 20, early stop after epoch 50

### Data:
- Splits: `splits/TCGA-ESCA/fold_0.csv` ... `fold_4.csv` (156 slides, patient-level, 3:1:1)
- Features: `data/TCGA-ESCA/features/` (159 .h5 files)
- Labels: EAC=0, ESCC=1

---

## Escalation Conditions

**STOP and report BLOCKED if:**
- Any contract test fails
- Trainer accesses test data
- Vendor source doesn't match historical commit
- Legacy replay shows incoherence
- Cannot generate required provenance artifacts

**User approval required for:**
- R3b GPU smoke launch
- Any R4 full program steps
- Any paper claim authorization

---

## Environment

```bash
cd /home/minhtt/Gmmamba_ours
# Python environment should have: torch, h5py, pandas, numpy, scikit-learn, pyyaml, joblib, tqdm
# GPU available for R3b only (after approval)
```

---

**Begin with R0 now.** Create the four registration documents in `research_os/` and `experiments/registry/`.