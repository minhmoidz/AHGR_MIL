# Evidence Ledger

## EV-BASELINE-P6-LUNG-F0

- **Status:** BASELINE_REFERENCE
- **Source:** `GRACE_MIL_Q1_READINESS_AUDIT_V2.md`
- **Output:** `results/p6_lung/TCGA-Lung/baseline_fold0/`
- **Metric:** AUROC=0.940433, AUPRC=0.923532, Accuracy=0.893023, Macro-F1=0.892568, ECE10=0.105919, Brier=0.101407, NLL=1.086006
- **Use:** Same-fold reference for GRACE-Reg M4 Lung fold0 gate.

## EV-GRACE-REG-M4-LUNG-F0-30EP

- **Status:** FAIL_RANKING_GATE
- **Experiment:** EXP-GRACE-REG-M4-LUNG-F0-30EP
- **Output:** `results/grace_m4_lung_fold0/grace_reg_no_routing_seed42_30ep_tmux1/`
- **Required files:** `metrics.json`, `predictions.csv`, `config.yaml`, `train.log`, `best_model.pth` all present.
- **Config:** TCGA-Lung fold0, seed 42, epoch 30, P6/w8yi split, `use_grace=true`, `grace_mode=loo_js`, `grace_routing=off`, `grace_control=none`, `patch_aux_gamma=0.0`, `group_aux_gamma=0.0`.
- **Metric:** Accuracy=0.902326, AUROC=0.914617, AUPRC=0.885941, Macro-F1=0.900386, ECE10=0.097257, Brier=0.096968, NLL=2.610560.
- **Delta vs EV-BASELINE-P6-LUNG-F0:** Accuracy +0.009303, AUROC -0.025816, AUPRC -0.037591, Macro-F1 +0.007818, ECE10 -0.008662, Brier -0.004439, NLL +1.524554.
- **Use:** Negative evidence for clean GRACE-Reg/no-routing M4 gate; do not use as positive paper claim.
## EV-GRACE-UNIFORM-RERUN2-LUNG-F0-30EP

- **Status:** PASS_DIAGNOSTIC
- **Experiment:** EXP-GRACE-UNIFORM-RERUN2-LUNG-F0-30EP
- **Output:** `results/grace_m4_lung_fold0/control_uniform_seed42_30ep_rerun2_current/`
- **Required files:** `metrics.json`, `predictions.csv`, `config.yaml`, `train.log`, `best_model.pth` all present.
- **Config:** TCGA-Lung fold0, seed 42, epoch 30, P6/w8yi split, `use_grace=true`, `grace_mode=loo_js`, `grace_routing=on`, `grace_control=uniform`, `patch_aux_gamma=0.0`, `group_aux_gamma=0.0`.
- **Metric:** Accuracy=0.906977, AUROC=0.939691, AUPRC=0.928336, Macro-F1=0.905002, ECE10=0.095854, Brier=0.091601, NLL=1.136630.
- **Delta vs EV-BASELINE-P6-LUNG-F0:** Accuracy +0.013954, AUROC -0.000742, AUPRC +0.004804, Macro-F1 +0.012434, ECE10 -0.010065, Brier -0.009806, NLL +0.050624.
- **Delta vs old uniform audit row:** AUROC -0.010684, AUPRC -0.015450, ECE10 +0.004108, Brier -0.000648, NLL +0.173546.
- **Delta vs clean no-routing:** AUROC +0.025074, AUPRC +0.042395, ECE10 -0.001403, Brier -0.005367, NLL -1.473930.
- **Use:** Positive diagnostic evidence that uniform identity-control is much stronger than clean no-routing and near-non-inferior to baseline on AUROC, but not yet enough for Q1 method expansion because NLL is slightly worse than baseline and old uniform strength was not exactly reproduced.

## EV-GRACE-UNIFORM-PROXY-LUNG-F1-30EP

- **Status:** FAIL_RANKING_GATE
- **Experiment:** EXP-GRACE-UNIFORM-PROXY-LUNG-F1-30EP
- **Output:** `results/grace_uniform_proxy/lung_fold1_seed42_30ep/`
- **Required files:** `metrics.json`, `predictions.csv`, `config.yaml`, `train.log`, `best_model.pth` all present.
- **Config:** TCGA-Lung fold1, seed 42, epoch 30, P6/w8yi split, `use_grace=true`, `grace_mode=loo_js`, `grace_routing=on`, `grace_control=uniform`, `patch_aux_gamma=0.0`, `group_aux_gamma=0.0`.
- **Metric:** Accuracy=0.935644, AUROC=0.964265, AUPRC=0.940973, Macro-F1=0.935566, ECE10=0.066309, Brier=0.064781, NLL=1.431079.
- **Baseline:** P6 Lung fold1 Accuracy=0.920792, AUROC=0.978186, AUPRC=0.973932, Macro-F1=0.920722, ECE10=0.076258, Brier=0.069975, NLL=0.492731.
- **Delta vs baseline:** Accuracy +0.014851, AUROC -0.013922, AUPRC -0.032958, Macro-F1 +0.014844, ECE10 -0.009949, Brier -0.005194, NLL +0.938347.
- **Use:** Negative evidence for uniform identity-control proxy expansion; do not use as positive method claim.

## EV-GRACE-UNIFORM-PROXY-RCC-F0-30EP

- **Status:** FAIL_AUPRC_GATE
- **Experiment:** EXP-GRACE-UNIFORM-PROXY-RCC-F0-30EP
- **Output:** `results/grace_uniform_proxy/rcc_fold0_seed42_30ep/`
- **Required files:** `metrics.json`, `predictions.csv`, `config.yaml`, `train.log`, `best_model.pth` all present.
- **Config:** TCGA-RCC fold0, seed 42, epoch 30, P6/Kidney split, `use_grace=true`, `grace_mode=loo_js`, `grace_routing=on`, `grace_control=uniform`, `patch_aux_gamma=0.0`, `group_aux_gamma=0.0`.
- **Metric:** Accuracy=0.972376, AUROC=0.979563, AUPRC=0.917899, Macro-F1=0.952133, ECE10=0.024157, Brier=0.050520, NLL=0.427830.
- **Baseline:** P6 RCC fold0 Accuracy=0.977901, AUROC=0.988404, AUPRC=0.950818, Macro-F1=0.961866, ECE10=0.024478, Brier=0.045231, NLL=0.521888.
- **Delta vs baseline:** Accuracy -0.005525, AUROC -0.008841, AUPRC -0.032919, Macro-F1 -0.009734, ECE10 -0.000321, Brier +0.005290, NLL -0.094059.
- **Use:** Mixed/negative proxy evidence; improves ECE/NLL but fails AUPRC and worsens Accuracy/Macro-F1/Brier.

## EV-CANDIDATE-E-MULTI-BACKBONE-F0

- **Status:** PASS_CONFIRMATORY
- **Experiment:** EXP-CANDIDATE-E-MULTI-BACKBONE
- **Output:** `results/candidate_e/multi_backbone/`
- **Required files:** `metrics.json`, `predictions.csv` across TransMIL, DSMIL, ACMIL, MambaMIL.
- **Config:** TCGA-ESCA fold0, seed 42, 50 epochs, CE vs LS ($\epsilon=0.05$).
- **Metric Highlights:**
  - **TransMIL:** CE (AUROC=1.0, NLL=0.0144, Brier=0.0024) vs LS (AUROC=1.0, NLL=0.0321, Brier=0.0056)
  - **DSMIL:** CE (AUROC=0.9957, NLL=0.1146, Brier=0.0604) vs LS (**AUROC=1.0**, **NLL=0.0694**, **Brier=0.0283**)
  - **ACMIL:** CE (AUROC=1.0, NLL=0.0663, Brier=0.0448) vs LS (AUROC=1.0, NLL=0.0997, Brier=0.0482)
  - **MambaMIL:** CE (AUROC=1.0, NLL=0.0226, Brier=0.0075) vs LS (AUROC=0.9786, NLL=0.1403, Brier=0.0412)
- **Use:** Confirmatory multi-backbone generalization evidence for Label Smoothing across 4 MIL architectures.

## EV-CANDIDATE-E-POOLED-ESCA-LUNG

- **Status:** PASS_CONFIRMATORY
- **Experiment:** EXP-CANDIDATE-E-POOLED-5FOLD
- **Output:** `results/candidate_e/confirmatory/`
- **Required files:** `predictions.csv` across all 5 folds of TCGA-ESCA ($n=156$) and TCGA-Lung ($n=647$).
- **Metric Highlights:**
  - **TCGA-ESCA:** CE NLL=0.9420 vs LS NLL=**0.2569** ($-$72.7\% relative reduction, $p < 0.001$).
  - **TCGA-Lung:** CE NLL=0.9033 vs LS NLL=**0.3297** ($-$63.5\% relative reduction, $p < 0.001$).
  - **Selective Prediction:** AURC reduced from 0.0523 to 0.0445 on ESCA; high-confidence error rate at $\tau=0.95$ reduced from 7.48\% to 5.34\%.
- **Use:** Core empirical foundation for IEEE paper manuscript.
