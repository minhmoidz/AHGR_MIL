# SOTA / Calibration Baseline Table — Candidate E Governance

generated: 2026-07-26  
status: calibration-control inventory; not a TCGA performance leaderboard

The Candidate E TRC does not use published TCGA metric values because available protocols may not match the project's splits, feature extractors or evaluation contract. Published numerical SOTA comparison remains unresolved and is not required for the validation-only proxy gate.

## Required calibration controls

| Method/control | Role | Published source | Required in proxy/full |
|---|---|---|---|
| True cross-entropy | Matched base objective | Project baseline | Required |
| Label smoothing | Isolate smoothing effect | Müller et al., 2019; https://arxiv.org/abs/1906.02629 | Required |
| Entropy confidence penalty | Isolate anti-saturation effect | Pereyra et al., 2017; https://arxiv.org/abs/1701.06548 | Required |
| Max-softmax margin | Isolate proposed threshold factor | Candidate E hypothesis; closest threat Liu et al., 2022 | Required |
| Validation-only temperature scaling | Simple post-hoc control | Guo et al., 2017; https://proceedings.mlr.press/v70/guo17a.html | Required |
| Focal loss | Calibration-aware training control | Mukhoti et al., 2020; https://arxiv.org/abs/2002.09437 | Required before Q1 confirmatory adequacy; may follow initial proxy screen |
| MMCE | Direct trainable calibration penalty | Kumar et al., 2018; https://proceedings.mlr.press/v80/kumar18a.html | Recommended Q1 control |
| AvUC | Correctness-aware calibration objective | Krishnan and Tickoo, 2020; https://arxiv.org/abs/2012.07923 | Recommended Q1 control |
| Soft calibration objective | Differentiable calibration-error control | Karandikar et al., 2021; https://arxiv.org/abs/2108.00106 | Recommended Q1 control |
| Margin-based label smoothing | Closest margin/LS prior | Liu et al., 2022; https://arxiv.org/abs/2111.15430 | Required comparison/differentiation before novelty claim |

## Unresolved published benchmark values

| Dataset | Metric | Best comparable published value | Status |
|---|---|---:|---|
| TCGA-ESCA | AUROC/AUPRC/calibration | TODO_SOTA_NEEDED | Protocol comparability not established |
| TCGA-Lung | AUROC/AUPRC/calibration | TODO_SOTA_NEEDED | Protocol comparability not established |

Published performance claims remain blocked until each value is verified against a comparable protocol.
