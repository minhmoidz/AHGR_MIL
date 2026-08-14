# Failed Runs

## EXP-GRACE-REG-M4-LUNG-F0-30EP — FAIL
**Commit:** 3edb5bcbe645239f69add9584bbc43e0b0b71286
**Metric:** AUROC=0.9146171289028432
**Failure reason:** Completed clean GRACE-Reg/no-routing Lung fold0 30ep, but AUROC dropped -0.025816 and AUPRC dropped -0.037591 versus the frozen P6 fold0 baseline, violating M4 ranking gate.
**Diagnosis:** GRACE auxiliary regularization without routing improved Accuracy/Macro-F1/ECE10/Brier but harmed ranking and NLL; it did not reproduce the uniform identity-control gain pattern.
**Action taken:** No code revert needed because this was a runtime-configuration experiment only; do not expand to Lung fold1/RCC proxy from this result.

---
