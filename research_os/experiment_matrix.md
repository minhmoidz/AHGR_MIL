# Experiment Matrix

| Experiment ID | Type | Dataset/Fold | Config | Primary Metric | Status | Output |
|---|---|---|---|---:|---|---|
| BASELINE | baseline reference | TCGA-Lung fold0 | P6 baseline | AUROC=0.940433 | BASELINE | `results/p6_lung/TCGA-Lung/baseline_fold0/` |
| EXP-GRACE-REG-M4-LUNG-F0-30EP | proxy/replication | TCGA-Lung fold0 | GRACE-Reg, routing off, control none, patch/group aux gamma 0 | AUROC=0.914617 | FAIL_RANKING_GATE | `results/grace_m4_lung_fold0/grace_reg_no_routing_seed42_30ep_tmux1/` |
| EXP-GRACE-UNIFORM-RERUN2-LUNG-F0-30EP | diagnostic/reproducibility | TCGA-Lung fold0 | GRACE uniform identity, routing on, patch/group aux gamma 0 | AUROC=0.939691 | PASS_DIAGNOSTIC | `results/grace_m4_lung_fold0/control_uniform_seed42_30ep_rerun2_current/` |
| EXP-GRACE-UNIFORM-PROXY-LUNG-F1-30EP | proxy | TCGA-Lung fold1 | GRACE uniform identity, routing on, patch/group aux gamma 0 | AUROC=0.964265 | FAIL_RANKING_GATE | `results/grace_uniform_proxy/lung_fold1_seed42_30ep/` |
| EXP-GRACE-UNIFORM-PROXY-RCC-F0-30EP | proxy | TCGA-RCC fold0 | GRACE uniform identity, routing on, patch/group aux gamma 0 | AUROC=0.979563 | FAIL_AUPRC_GATE | `results/grace_uniform_proxy/rcc_fold0_seed42_30ep/` |

## Candidate E v2 — conditional matrix

Status: `PENDING_TRC_APPROVAL / NO COMPUTE AUTHORIZED`

Canonical machine-readable matrix:

- `experiments/candidate_e/candidate_e_matrix.yaml`

Governance artifacts:

- `research_os/candidate_e_target_result_contract.md`
- `research_os/candidate_e_experiment_plan.md`
- `research_artifacts/dialectical_validation_HYP-CAL-E-001.md`
- `research_os/candidate_e_prior_art_risk.md`

The sequence is fixed: code readiness → smoke → ESCA fold-0 validation-only factorial proxy → ESCA fold-1 fixed-variant replication → conditional fresh ESCA main. Full ESCA, factorial extension, Lung, and test access remain unauthorized until their preceding gates and user budget approvals pass.
