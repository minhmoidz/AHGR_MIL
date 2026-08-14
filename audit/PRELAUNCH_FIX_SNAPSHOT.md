# Prelaunch Fix Snapshot (Before-State Manifest)

Captured before any prelaunch-gate edits, per task section C1.
Timestamp of capture: 2026-08-02 (session start, ~14:31 local).

## 1. Root commit

```
3edb5bcbe645239f69add9584bbc43e0b0b71286
```

Root git log (last 10):
```
3edb5bc Apply proofreading corrections
ef41d82 Add GRACE v1.1 readiness audit plan
e9bc8c4 Freeze pre-GRACE audit and direction artifacts
cf2d64c Update dsmil-wsi snapshot pointer
c0f9705 Update Meta_Ours snapshot pointer
65028b8 Snapshot pre-GRACE project state
```

## 2. Root `git status --porcelain` (verbatim, at capture time)

```
 M ACMIL/ACMIL/run_esca.py
 D CAMELYON16_UNI_HF_FILE_AUDIT.csv
 D CAMELYON16_UNI_READINESS_REPORT.md
 D DAY1_5_CALIBRATION_AUDIT.csv
 D DAY1_5_CALIBRATION_SUMMARY.csv
 D DAY1_5_SPLIT_CALIBRATION_AUDIT_REPORT.md
 D DAY1_5_SPLIT_LEAKAGE_AUDIT.csv
 D DAY1_CORE_DELTAS.csv
 D DAY1_EVIDENCE_AUDIT.csv
 D DAY1_EVIDENCE_AUDIT_REPORT.md
 D DAY1_EVIDENCE_SUMMARY.csv
 D DAY1_LUNG_PHASE_SUMMARY.csv
 D DAY1_PHASE_SUMMARY.csv
 D GRACE_MIL_Q1_READINESS_AUDIT_V2.md
 D GRACE_MIL_RESEARCH_DIRECTION_V1.md
 M Meta_Ours
 D OFFICIAL_PRE_GRACE_RESULTS.md
 D PAPER_WRITING_AGENT_PROMPT.md
 D README.md
 D RESNET18_VS_UNI_FAILURE_ANALYSIS.md
 D SNAPSHOT_2026-07-08.md
 M TransMIL/TransMIL/run_esca.py
 D audit_metrics.py
 D collect_cga_cls_results.sh
 D collect_er_cls_results.sh
 D common_evaluator.py
 D comprehensive_benchmark_report.md
 D conference_101719.pdf
 D conference_101719.tex
 M dsmil-wsi
 D precache_groupings.py
 D resume_download.sh
 D run_cga_cls_ablation.sh
 D run_cga_cls_controlled.sh
 D run_cga_cls_lung_parallel.sh
 D run_cga_cls_parallel.sh
 D run_er_cls_controlled.sh
 D run_esca.py
 D run_esca_156_retrain.sh
 D run_gmmamba_dataset.sh
 D run_one_baseline_esca.sh
 D run_one_baseline_lung.sh
 D run_ours_after_gmmamba.sh
 D run_ours_gmmamba_dataset.sh
 D run_parallel_esca.sh
 M splits/TCGA-Lung/fold_0.csv
 M splits/TCGA-Lung/fold_1.csv
 M splits/TCGA-Lung/fold_2.csv
 M splits/TCGA-Lung/fold_3.csv
 M splits/TCGA-Lung/fold_4.csv
?? AGENT_PROMPT_CANDIDATE_A_REBUILD.md
?? AGENT_PROMPT_TEST_INFERENCE.md
?? AGENT_TASKS.md
?? CANDIDATE_A_Q1_RESEARCH_PLAN.md
?? CandidateA_Rebuild/
?? HIER_MIL_DEEP_RESEARCH_PROMPT.md
?? TODO_AGENT.md
?? archive/
?? audit/
?? audit_full.zip
?? best_result.md
?? claim-evidence-table.md
?? debug.txt
?? decision_log.md
?? diagnostics/
?? evidence_ledger.md
?? experiment-plan.md
?? experiment_matrix.md
?? experiment_notes.md
?? experiment_plan.md
?? experiments/candidate_e/
?? experiments/registry/
?? experiments/runbooks/
?? extract_user_prompt.py
?? extract_user_prompt2.py
?? failed_runs.md
?? fix_harvest.py
?? fix_mode_rules.py
?? generate_report.sh
?? hypothesis_registry.md
?? logs/
?? nohup.out
?? novelty_risk_report.md
?? output_test.txt
?? paper_candidate_e/
?? prior_art_competition_table.md
?? project_state.md
?? reports/
?? research_artifacts/
?? research_direction.md
?? research_os/
?? result_adequacy_report.md
?? results.tsv
?? run_ablations_esca.sh
?? run_full_confirmatory.sh
?? run_lung_5fold_tmux.sh
?? run_lung_confirm_tmux.sh
?? run_pipeline.sh
?? run_proxy_fold0.sh
?? run_replication_fold1.sh
?? run_research_tmux.sh
?? run_smoke_test.sh
?? run_test_inference.sh
?? run_ts_validation.sh
?? runner.py
?? scripts/
?? setup_test_inference.sh
?? sota_baseline_table.md
?? splits/TCGA-ESCA/fold_0_train_val.csv
?? splits/TCGA-ESCA/fold_1_train_val.csv
?? splits/TCGA-ESCA/fold_2_train_val.csv
?? splits/TCGA-ESCA/fold_3_train_val.csv
?? splits/TCGA-ESCA/fold_4_train_val.csv
?? splits/TCGA-Lung/fold_0_train_val.csv
?? splits/TCGA-Lung/fold_1_train_val.csv
?? splits/TCGA-Lung/fold_2_train_val.csv
?? splits/TCGA-Lung/fold_3_train_val.csv
?? splits/TCGA-Lung/fold_4_train_val.csv
?? splits/TCGA-RCC_Sample/
?? splits/canonical/
?? target_result_contract.md
?? test.txt
?? torch_debug.txt
?? verify.py
?? verify2.py
?? verify3.py
```

## 3. Meta_Ours submodule state

- gitlink in root HEAD: `6779549d2c994fd88d973fbb097cd99d9e0817dd`
- actual submodule HEAD: `6779549d2c994fd88d973fbb097cd99d9e0817dd` (matches gitlink)
- `git status --porcelain` inside `Meta_Ours/`:
```
 M core_ours.py
 M run_ours.py
 M tests/run_p0_verify.py
 M tests/smoke_test_hier.py
 M utils/createmode.py
?? models/calibration_loss.py
?? models/focal_loss.py
?? models/grace.py
?? predict_candidate_e_fold.py
?? tests/test_candidate_e_calibration.py
?? tests/test_candidate_e_trainer_contract.py
?? tests/test_grace_loss.py
?? train_candidate_e_fold.py
```

## 4. Relevant existing output directories

`results/canonical/TCGA-Lung/`:
- `ACMIL_seed42_fold0/` (pre-existing completed run: config.yaml, metrics.json, predictions.csv, train.log, best_model.pth; no provenance.yaml)
- `DSMIL_seed42_fold0/` (pre-existing completed run: same set; no provenance.yaml)
- `hier_seed42_fold2/` EMPTY (partial from unauthorized batch launch, 2026-08-02 14:10)
- `hier_seed42_fold3/` EMPTY (partial from unauthorized batch launch, 2026-08-02 14:10)

`results/_archive/`:
- `wrong_backbone/` contains 5 unidirectional artifacts (see §7)
- `interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/` contains 6 quarantined partial dirs
  - `hier_seed42_fold0`, `hier_seed42_fold1`
  - `hier_seed42_fold0_race_condition`, `hier_seed42_fold1_race_condition`
  - `hier_seed42_fold0_unauthorized_batch_launch`, `hier_seed42_fold1_unauthorized_batch_launch`

## 5. Active repo-owned HIER process commands

None. `ps aux` filtered for `run_ours|run_esca|run_canonical|train|test` returned no repo-owned processes.

## 6. GPU processes observed

```
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
0, NVIDIA GeForce RTX 4090, 3471 MiB, 10 %

nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
3878398, python, 3420 MiB
```
PID 3878398 belongs to user `khoipv` (`python -m qavu run --config ...`), a different project. NOT repo-owned. Left untouched.

## 7. Verified archive layout note (C7 input)

`results/_archive/wrong_backbone/` contains exactly these 5 unidirectional-quarantine dirs:
- `hier_seed42_fold0/`
- `hier_seed42_fold1/`
- `canonical_TCGA-Lung_hier_seed42_fold2/`   <-- original name was `hier_seed42_fold2`; archived under a RENAMED/FLATTENED dir
- `ier_seed42_fold0/`
- `uniform_ctrl_seed42_fold0/`

`results/_archive/wrong_backbone/MOVE_LOG.csv` lists the original→moved mappings (5 rows). The archive is therefore a FLATTENED/renamed layout for `hier_seed42_fold2`; original relative tree NOT fully preserved.

## 8. Destination files this session will edit or create

Edit:
- `scripts/run_with_provenance.sh`
- `scripts/run_canonical_lung.sh`
- `audit/CANONICAL_LUNG_RUN_MATRIX.md`
- `audit/PROVENANCE_WRAPPER_TEST.md`
- `audit/CANONICAL_LUNG_PRELAUNCH_GATE.md`
- `audit/A1c_restore.md`
- `audit/INTERRUPTED_RUNS.md`
- `audit/MOVE_LOG.csv` (append)

Create:
- `audit/PRELAUNCH_FIX_SNAPSHOT.md` (this file)

Verify-only (already matches required content):
- `scripts/env.sh`

## 9. Reference hashes at snapshot time

- `GMMamba/GMMamba/models/IMM.py`: `63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746`
- `audit/backup/IMM.py.head`: `63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746` (byte-for-byte `git show HEAD:...`)
- `audit/backup/IMM.py.current`: `e54bfbbdf274ec59de5baa9bd283eb598bb12b998a6bf6639b0d7821b25e179c` (reconstructed fallback evidence, NOT pre-restore snapshot)
- `MambaMIL/MambaMIL/mamba/mamba_ssm/modules/bimamba.py`: `4c39af8c6955d652c33f2ad28e27f4aa04f4bda59a95fdd14553eca1df3cef77`

## 10. No process will be terminated by this session

No repo-owned HIER process exists; therefore no termination action is taken.
