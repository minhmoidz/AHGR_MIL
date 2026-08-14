# Candidate A (Ours-GMMamba) — Q1 Publication Research Plan

**Date:** 2026-07-29  
**Status:** Ready for execution  
**Target Venue:** CMIG / IEEE JBHI (Q1) — assessed as "Possible future target" in task list  
**Paper Type:** Protocol-aware reliability & selective-prediction analysis (empirical methodology paper)

---

## 1. Executive Summary

### Why Candidate A is the Only Viable Q1 Path

| Candidate | Q1 Viability | Blocker |
|-----------|-------------|---------|
| **Candidate A (Ours-GMMamba)** | ✅ **STRONG** | Historical ESCA results show +4.07pp AUROC, -9.38pp ECE10 over baselines; magnitude matches Tier A expectations; defined rebuild path exists |
| GRACE Family | ❌ FAILED | All variants failed Lung ranking gates (AUROC -1.9 to -2.6pp, AUPRC -2.7 to -3.8pp); uniform control failed fold1/RCC proxy |
| Candidate E (Calibration/LS) | ❌ NOT NOVEL | CRITICAL prior art threat: Pereyra 2017 (entropy penalty), Liu 2022 (margin-LS), MMCE (Kumar 2018), AvUC (Krishnan 2020), Focal Loss (Mukhoti 2020) |

**Verdict:** Focus 100% on Candidate A Independent Rebuild (R0–R4). This is the only path with historical Q1-magnitude evidence, a clear methodological contribution (protocol-aware evaluation framework), and an auditable rebuild plan.

---

## 2. Data Assets Inventory — COMPLETE ASSESSMENT

### 2.1 Historical Ours-GMMamba Results (Complete 5-fold, TCGA-ESCA & TCGA-Lung)

**Location:** `.claude/worktrees/agent-a68bce94aa08249d4/results/Ours-GMMamba/`

| Dataset | Folds | Status | Artifacts Present |
|---------|-------|--------|-------------------|
| TCGA-ESCA | 5/5 | ✅ COMPLETE | `best_model.pth`, `config.yaml`, `predictions.csv`, `metrics.json`, `train.log`, `runner.log` |
| TCGA-Lung | 5/5 | ✅ COMPLETE | Same artifacts present |
| TCGA-ESCA-152 | 5/5 | ✅ COMPLETE | Same artifacts present |
| TCGA-ESCA-ResNet18 | 5/5 | ✅ COMPLETE | Same artifacts present |

**Historical Performance (Direct Protocol, 5-Fold OOF):**

| Method | Accuracy | AUROC | AUPRC | ECE10 | NLL | Brier |
|--------|----------|-------|-------|-------|-----|-------|
| **Ours-GMMamba (`v_temp2_cga_ls_cls`) ESCA** | **0.9423** | **0.9749** | **0.9807** | **0.0259** | **0.1946** | **0.0509** |
| MambaMIL base | 0.9231 | 0.9394 | 0.9474 | 0.0585 | 0.5304 | 0.0714 |
| TransMIL base | 0.9167 | 0.9530 | 0.9376 | 0.0655 | 0.4000 | 0.0687 |
| DSMIL base | 0.8910 | 0.9594 | 0.9650 | 0.0785 | 0.2979 | 0.0856 |
| ACMIL base | 0.8910 | 0.9552 | 0.9622 | 0.0307 | 0.2777 | 0.0829 |
| GMMamba base | 0.8654 | 0.9342 | 0.9292 | 0.1197 | 0.9969 | 0.1166 |
| IBMIL base | 0.8654 | 0.9375 | 0.9569 | 0.1859 | 0.4808 | 0.1449 |

**Gaps over baselines (ESCA):**
- AUROC: +4.07pp over GMMamba, +1.55pp over DSMIL
- ECE10: -9.38pp vs GMMamba (significant calibration improvement)
- NLL: -0.80 vs GMMamba

### 2.2 Architecture Source Code — PRESERVED & VERIFIED

**Location:** `.claude/worktrees/agent-a09c61b0ec7e36713/code/` (commit `72a5bbfe3e0ebde4742c60e2a3244d31ec015763`)

| Component | File | Status |
|-----------|------|--------|
| Core training/validation | `core_ours.py` | ✅ Complete (271 lines) |
| Runner script | `run_ours.py` | ✅ Complete (430 lines) |
| AHGR Module | `ours_models/AHGR_module.py` | ✅ Complete (67 lines) |
| CGA + CLS Module | `ours_models/cross_group_attention.py` | ✅ Complete (70 lines) |
| Config (target) | `configs/v_temp2_cga_ls_cls.yaml` | ✅ Complete (17 lines) |

**Frozen Historical Architecture Target:**
```yaml
epochs: 100
num_subbags: 10
mask_ratio: 0.3
AHGR: enabled (alpha=0.5, beta=0.3, range=[0.5,2.0], temp=2.0)
CGA + learnable CLS: enabled
label_smoothing: 0.05
group_entropy_weight: 0.01
entropy_reg_weight: 0.0
optimizer: AdamW (lr=1e-4, weight_decay=1e-5)
scheduler: cosine annealing
```

### 2.3 Data & Splits — SUFFICIENT

| Resource | TCGA-ESCA | TCGA-Lung | Status |
|----------|-----------|-----------|--------|
| Feature files (.h5) | 159 slides | 1,043 slides (all_features/) | ✅ Sufficient |
| 5-fold splits (patient-level) | 5 folds × 156 slides | 5 folds × 1,043 slides | ✅ Complete |
| Train/Val/Test split | 3:1:1 ratio | 3:1:1 ratio | ✅ Verified no leakage |
| Label mapping | EAC (0) / ESCC (1) | Binary | ✅ Clear |

### 2.4 Baseline Results — COMPLETE FOR ESCA

All 6 baselines have complete 5-fold results with predictions/checkpoints in `results/`:
- GMMamba, MambaMIL, TransMIL, DSMIL, ACMIL, IBMIL

### 2.5 Existing Analysis Artifacts — READY FOR PAPER

| Artifact | Path | Status |
|----------|------|--------|
| Protocol matrix (all families) | `reports/analyses/candidate_a/protocol_matrix.tsv` | 186 rows |
| Fold-level metrics (all) | `reports/analyses/candidate_a/fold_metrics.tsv` | 170 rows |
| Pooled OOF metrics | `reports/analyses/candidate_a/pooled_oof_metrics.tsv` | 34 rows |
| Replay metrics (verified) | `reports/analyses/candidate_a/replay_metrics_20260729.tsv` | 37 rows |
| Temperature scaling | `reports/analyses/temperature_scaling_report.md` | Complete |
| Selective prediction | `reports/analyses/selective_prediction_report.md` | Complete |
| Risk-coverage curves | `reports/analyses/candidate_a/risk_coverage.tsv` | 555 rows |

---

## 3. Q1 Paper Framing — PROTOCOL-AWARE RELIABILITY ANALYSIS

### 3.1 Core Contribution (Methodology Paper, Not Architecture Paper)

> **Title Candidate:** "Protocol-Aware Reliability and Selective Prediction in Whole-Slide Image MIL: A Case Study on TCGA-ESCA with Negative Evidence from TCGA-Lung and GRACE-MIL"

> **Abstract Claim:** We demonstrate that WSI MIL reliability/selective-prediction behavior is fundamentally protocol- and dataset-dependent. Our pre-GRACE Ours-GMMamba achieves strong discrimination and calibration on TCGA-ESCA (AUROC 0.975, ECE10 0.026), but this does not generalize to TCGA-Lung. Learned reliability routing (GRACE-MIL) fails ranking gates on Lung. Validation-only temperature scaling often dominates train-time calibration objectives. We propose protocol-separated evaluation as a new standard for WSI MIL reliability claims.

### 3.2 Allowed Claims (Post-Rebuild, Post-Evidence-Freeze)

| Claim | Evidence Required | Status |
|-------|-------------------|--------|
| Ours-GMMamba achieves strong ESCA reliability profile | Fresh 5-fold OOF rebuild + matched baselines | R4 required |
| Reliability/selective-prediction is protocol-dependent | Direct vs P1/P5/P6/GRACE comparison | ✅ Analysis done |
| GRACE learned routing fails Lung ranking | GRACE audit (M4/M5 gates failed) | ✅ Documented |
| Validation-only TS often beats train-time calibration | Temperature scaling report | ✅ Done |
| Lung blocks broad SOTA/selective-prediction claims | Selective prediction report | ✅ Done |

### 3.3 Forbidden Claims (Even After Rebuild)

- ❌ "Ours-GMMamba is SOTA across datasets"
- ❌ "GRACE/HIER improves WSI MIL broadly"
- ❌ "Ours improves selective prediction on Lung"
- ❌ "Universal calibration improvement" (without TS comparison)
- ❌ Mixing Direct/P1/P5/P6/GRACE result families without protocol labels

---

## 4. Rebuild Execution Plan (R0–R4 from CANDIDATE_A_COMPLETION_TASKS.md)

### Phase R0: Registration & Protocol Freeze (No Compute)
**Deliverables:**
- `research_os/candidate_a_rebuild_protocol.md`
- `research_os/candidate_a_rebuild_target_result_contract.md`
- `research_os/candidate_a_rebuild_hypothesis.md`
- `experiments/registry/EXP-20260729-ESCA-F0-S42-CANDIDATEA-REBUILD-SMOKE.yaml`

**Key Contract Fields:**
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

### Phase R1: Vendor Historical Source (No Compute)
**Create:** `CandidateA_Rebuild/vendor/ahgr_72a5bbf/`
- Copy from `.claude/worktrees/agent-a09c61b0ec7e36713/code/` (models/, ours_models/, datasets/, utils/, mamba/, configs/)
- **Exclude:** `__pycache__`, cached groups, logs, old results
- **Create:** `SOURCE_MANIFEST.tsv`, `CHECKSUMS.sha256`, `SOURCE_IDENTITY.md`
- **Verify:** No `Meta_Ours` import; exact historical source

### Phase R2: Fresh Test-Blind Runner & Contract Tests (Code Only)
**Create:**
```
CandidateA_Rebuild/
  train_candidate_a_fold.py       # Train/val only, NO test access
  predict_candidate_a_fold.py     # ONLY test-access program (requires auth)
  provenance.py
  configs/gmmamba_core.yaml
  configs/ahgr_full.yaml
  configs/ablations/
  tests/test_candidate_a_rebuild_contract.py
scripts/run/run_candidate_a_rebuild.sh
scripts/run/run_candidate_a_test_inference.sh
```

**Trainer Requirements:**
1. Accept ONLY train+val CSV; REJECT any test row before H5 access
2. Record SHA-256 of split, config, vendor tree, runner source, feature manifest, env
3. Resolve features ONLY under `data/TCGA-ESCA/features`; reject stale/outside paths
4. Deterministic grouping from H5 coords; NO `.pkl` caches
5. Instantiate from vendored source directly; NO legacy CUDA-forcing factory
6. Val-only checkpoint selection: max AUROC → AUPRC → min NLL → Brier → earliest epoch
7. Write sealed `selection.json` before test inference possible
8. Atomic writes; resume only on identical hashes

**Mandatory Tests (run in tmux):**
- Existing `reports/analyses/tests/test_candidate_a.py`
- New: vendor identity, no Meta_Ours import, test-split rejection, patient separation, cache rejection, hash-drift rejection, output collision rejection, checkpoint-resume identity, prediction schema compatibility

### Phase R3: Forensic Replay & Validation-Only Fold-0 Smoke

**R3a. Legacy Replay (No GPU)**
- Load historical fold-0 checkpoint from worktree
- Re-infer predictions using vendored code
- Compare to worktree prediction sidecar
- Output: `reports/audits/CANDIDATE_A_LEGACY_REPLAY_AUDIT_20260729.md`
- Label: `LEGACY_REPLAY_COHERENT / NOT_PAPER_EVIDENCE`

**R3b. Fresh Fold-0 Smoke (REQUIRES USER APPROVAL + GPU)**
- Single tmux session: `candidate-a-esca-f0-smoke-<timestamp>`
- Staged redacted `fold_0_train_val.csv` only
- Unique run ID, explicit GPU assignment
- Output: `results/CandidateA_Rebuild/<run-id>/`
- **Success Criteria:**
  - No test CSV/H5/loader/path access
  - Forward/backward + val metrics complete, no NaN/Inf
  - Deterministic group construction
  - Val predictions pass schema checks
  - Selection record complete
  - Manifest/checksum validation passes
  - Interruption/resume rehearsal works
- **STOP** until smoke audit passes + user approves next phase

### Phase R4: Full Program (FUTURE — Requires Separate Approvals)

After R3b passes + user approval:
1. Matched val-only fold-0: GMMamba-core vs full Ours-GMMamba
2. Fresh 5-fold ESCA arms: core, +LS, +CGA+CLS, +AHGR, full
3. Fresh external baseline adapters (after contract readiness)
4. Separately authorized test inference (after all checkpoints sealed)
5. Exact 156-patient OOF coverage, population fold SD, val-fitted TS, paired bootstrap
6. Fresh adequacy decision + evidence freeze

---

## 5. Data Sufficiency Assessment — VERDICT: **SUFFICIENT FOR Q1**

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Complete historical architecture | ✅ | Worktree commit `72a5bbfe` has all source |
| Complete historical ESCA results | ✅ | 5 folds × 7 methods with predictions/checkpoints |
| Complete historical Lung results | ✅ | 5 folds × 7 methods (for negative evidence) |
| Complete baseline results (ESCA) | ✅ | All 6 baselines 5-fold complete |
| Clean 5-fold splits (patient-level) | ✅ | Verified no leakage |
| Sufficient feature data | ✅ | 159 ESCA slides, 1043 Lung slides |
| Protocol-separated evidence | ✅ | Direct, P1, P5, P6, GRACE blocks documented |
| Temperature scaling analysis | ✅ | Done for all methods/datasets |
| Selective prediction analysis | ✅ | Risk-coverage, AURC, high-confidence errors |
| Prior art awareness | ✅ | GRACE audit documents novelty threats |
| Venue fit assessment | ✅ | CMIG/JBHI listed as "Possible future target" |

**Missing (to be created during rebuild):**
- Fresh independent-rebuild evidence (R0–R4)
- Validation-set probabilities for proper temperature scaling
- Matched baseline adapters under new protocol

---

## 6. Timeline Estimate

| Phase | Duration | Compute | Blocking Factor |
|-------|----------|---------|-----------------|
| R0 Registration | 1 day | None | Documentation only |
| R1 Vendor Source | 1 day | None | File copy + checksums |
| R2 Runner + Tests | 2-3 days | None | Code implementation + test pass |
| R3a Legacy Replay | 1 day | None | Deterministic replay |
| R3b Fold-0 Smoke | 1-2 days | **1 GPU × ~100 epochs** | User approval required |
| **R4 Full Program** | **2-3 weeks** | **5 GPUs × 5 folds × ~100 epochs** | Separate approvals per stage |

**Total to first paper-ready evidence:** ~3-4 weeks (R0–R3b + R4 start)

---

## 7. Risk Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Fresh rebuild doesn't match historical scores | High | Medium | Explicitly framed as independent rebuild; legacy scores are reference only |
| Lung remains weak in fresh rebuild | High | Low | Already framed as negative/mixed evidence; strengthens protocol-dependence claim |
| Baseline adapters fail to reproduce | Medium | High | Build adapters incrementally; validate each before full 5-fold |
| Prior art invalidates novelty | Low | High | Position as methodology/analysis paper, not architecture novelty |
| Compute constraints delay R4 | Medium | Medium | Phased approach; each fold independent |

---

## 8. Next Immediate Actions (This Session)

1. **Execute R0** — Create the 4 registration documents
2. **Execute R1** — Vendor historical source with manifests/checksums
3. **Execute R2a–R2d** — Implement fresh test-blind runner + contract tests
4. **Run contract tests in tmux** — Must pass before GPU access
5. **Execute R3a** — Legacy replay audit (no compute)

**After R3a passes + user approval → Launch R3b fold-0 smoke in tmux**

---

## 9. Agent Handoff Prompt

See `AGENT_PROMPT_CANDIDATE_A_REBUILD.md` for the exact prompt to give to the execution agent.

---

**Decision:** This plan is ready for execution. The Candidate A independent rebuild is the only viable Q1 path. All data assets are verified sufficient. The rebuild protocol is defined in `CANDIDATE_A_COMPLETION_TASKS.md` Sections R0–R3. Proceed with R0–R1 immediately.