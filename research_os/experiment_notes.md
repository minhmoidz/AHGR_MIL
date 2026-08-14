# Experiment Notes

## BASELINE
**Objective:** Frozen P6 Lung fold-0 baseline from `GRACE_MIL_Q1_READINESS_AUDIT_V2.md`.
**Files changed:** None.
**Expected outcome:** Reference only.
**Result:** AUROC=0.940433, Accuracy=0.893023, AUPRC=0.923532, Macro-F1=0.892568, ECE10=0.105919, Brier=0.101407, NLL=1.086006.

---

## EXP-GRACE-REG-M4-LUNG-F0-30EP
**Date:** 2026-07-19 12:14 +07
**Hypothesis:** Clean GRACE-Reg/no-routing can reproduce the beneficial identity-control behavior because the useful signal may come from GRACE auxiliary regularization rather than learned routing.
**Files changed:** None before run.
**Key change:** Runtime configuration only: `--grace_routing off --grace_control none --patch_aux_gamma 0 --group_aux_gamma 0`.
**Expected effect on metric:** AUROC should be non-inferior to frozen P6 fold-0 baseline within 1 pp; calibration/threshold metrics should not materially regress.
**Output directory:** `/home/minhtt/Gmmamba_ours/results/grace_m4_lung_fold0/grace_reg_no_routing_seed42_30ep_tmux1`
**Actual result:** FAIL_RANKING_GATE — completed with metrics.json/predictions.csv; AUROC=0.914617, AUPRC=0.885941, Accuracy=0.902326, Macro-F1=0.900386, ECE10=0.097257, Brier=0.096968, NLL=2.610560.
**Keep/discard reason:** Do not expand to Lung fold1/RCC proxy yet because AUROC dropped -0.025816 and AUPRC dropped -0.037591 versus the frozen P6 fold-0 baseline, violating M4 kill criteria despite improved Accuracy/Macro-F1/ECE10/Brier.

---

## EXP-GRACE-UNIFORM-RERUN2-LUNG-F0-30EP
**Date:** 2026-07-19 20:45 +07
**Hypothesis:** The old uniform identity-control may be the only positive GRACE-family signal; rerunning it on current code will test whether that result is reproducible or an artifact.
**Files changed:** None before run.
**Key change:** Runtime configuration: `--grace_routing on --grace_control uniform --patch_aux_gamma 0 --group_aux_gamma 0`.
**Expected effect on metric:** Strong pass if AUROC/AUPRC are near old uniform result; pass if AUROC/AUPRC remain non-inferior to P6 baseline within 1 pp while calibration does not materially regress.
**Output directory:** `/home/minhtt/Gmmamba_ours/results/grace_m4_lung_fold0/control_uniform_seed42_30ep_rerun2_current`
**Actual result:** BORDERLINE/PASS_DIAGNOSTIC — completed with metrics.json/predictions.csv; AUROC=0.939691, AUPRC=0.928336, Accuracy=0.906977, Macro-F1=0.905002, ECE10=0.095854, Brier=0.091601, NLL=1.136630.
**Keep/discard reason:** Keep as diagnostic evidence. It nearly matches baseline AUROC (-0.000742), improves AUPRC/Accuracy/Macro-F1/ECE10/Brier, but does not reproduce the old uniform AUROC/AUPRC/NLL strength exactly and NLL is slightly worse than baseline. It is still much stronger than clean no-routing and should be investigated before proxy expansion.

---

## EXP-GRACE-UNIFORM-PROXY-LUNG-F1-30EP
**Date:** 2026-07-20 05:34 +07
**Hypothesis:** If uniform identity-control is the only live GRACE-family candidate, then it should not fail the Lung fold1 ranking/calibration proxy.
**Files changed:** None before run.
**Key change:** Runtime configuration: `--grace_routing on --grace_control uniform --patch_aux_gamma 0 --group_aux_gamma 0` on TCGA-Lung fold1.
**Expected effect on metric:** AUROC/AUPRC should be non-inferior to the selected P6 Lung fold1 baseline within 1 pp, and ECE/Brier/NLL should not materially regress.
**Output directory:** `/home/minhtt/Gmmamba_ours/results/grace_uniform_proxy/lung_fold1_seed42_30ep`
**Actual result:** FAIL_RANKING_GATE — completed with metrics.json/predictions.csv; AUROC=0.964265, AUPRC=0.940973, Accuracy=0.935644, Macro-F1=0.935566, ECE10=0.066309, Brier=0.064781, NLL=1.431079.
**Keep/discard reason:** Do not expand to ESCA/5-fold because Lung fold1 loses AUROC -0.013922 and AUPRC -0.032958 versus P6 Lung fold1 baseline, despite improved Accuracy/Macro-F1/ECE10/Brier.

---

## EXP-GRACE-UNIFORM-PROXY-RCC-F0-30EP
**Date:** 2026-07-20 05:34 +07
**Hypothesis:** If uniform identity-control generalizes beyond Lung fold0, then RCC fold0 should improve at least two key metrics or avoid material degradation versus the P6 RCC fold0 baseline.
**Files changed:** None before run.
**Key change:** Runtime configuration: `--grace_routing on --grace_control uniform --patch_aux_gamma 0 --group_aux_gamma 0` on TCGA-RCC fold0.
**Expected effect on metric:** Improve at least 2/5 key metrics versus P6 RCC fold0 baseline and avoid severe Brier/NLL degradation.
**Output directory:** `/home/minhtt/Gmmamba_ours/results/grace_uniform_proxy/rcc_fold0_seed42_30ep`
**Actual result:** FAIL_AUPRC_GATE — completed with metrics.json/predictions.csv; AUROC=0.979563, AUPRC=0.917899, Accuracy=0.972376, Macro-F1=0.952133, ECE10=0.024157, Brier=0.050520, NLL=0.427830.
**Keep/discard reason:** Keep as negative/mixed diagnostic evidence only. RCC improves ECE/NLL, but AUPRC drops -0.032919 and Accuracy/Macro-F1/Brier worsen versus P6 RCC fold0 baseline.

---
