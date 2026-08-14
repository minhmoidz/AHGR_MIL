# Best Result

**As of:** 2026-07-20T05:27:45+07:00  
**Experiment:** EXP-GRACE-UNIFORM-RERUN2-LUNG-F0-30EP  
**Commit:** 3edb5bcbe645239f69add9584bbc43e0b0b71286  
**Metric:** AUROC = 0.9396912611198325  
**Delta over baseline:** -0.0007417388801674862 AUROC; AUPRC +0.004804; Accuracy +0.013954; Macro-F1 +0.012434; ECE10 -0.010065; Brier -0.009806; NLL +0.050624.  
**Description:** Uniform identity-control rerun on current code; near-baseline AUROC, improved AUPRC/threshold/calibration except NLL, and much stronger than clean no-routing.  

**Files changed from baseline:**  
- None in source code; runtime configuration only: `--grace_routing on --grace_control uniform --patch_aux_gamma 0 --group_aux_gamma 0`.

**Reproducibility:**  
- Seed: 42  
- Dataset/fold: TCGA-Lung fold0  
- Split: `/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/fold_0.csv`  
- Output: `results/grace_m4_lung_fold0/control_uniform_seed42_30ep_rerun2_current/`  
- Runtime: approximately 23144 seconds.  

**Status:** This result is in `results.tsv` and `experiment_matrix.md` as PASS_DIAGNOSTIC, not as confirmatory paper evidence.
