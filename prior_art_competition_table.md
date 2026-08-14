# Prior Art Competition Table — Candidate E

generated: 2026-07-26  
scope: Candidate E calibration-only objective  
evidence basis: verified original-source metadata/pages; no local paper-qa index available

## Proposed contribution under assessment

A factorial WSI MIL training study of true CE, label smoothing, normalized entropy anti-saturation, and a max-softmax confidence-margin penalty, evaluated primarily by NLL/Brier with AUROC/AUPRC noninferiority and validation-only temperature scaling controls.

## Competition table

| Paper | Year / venue | Main method | Overlap | Threat | Evidence |
|---|---|---|---|---|---|
| Pereyra et al., *Regularizing Neural Networks by Penalizing Confident Output Distributions* | 2017 | Low-entropy confidence penalty; label smoothing comparison | Direct entropy/LS overlap | Critical for component novelty | https://arxiv.org/abs/1701.06548 |
| Guo et al., *On Calibration of Modern Neural Networks* | ICML 2017 | Temperature scaling | Mandatory simple post-hoc control | High | https://proceedings.mlr.press/v70/guo17a.html |
| Kumar et al., *Trainable Calibration Measures for Neural Networks from Kernel Mean Embeddings* | ICML 2018 | MMCE jointly trained with NLL | Direct train-time calibration objective | High | https://proceedings.mlr.press/v80/kumar18a.html |
| Müller et al., *When Does Label Smoothing Help?* | NeurIPS 2019 | Analysis of label smoothing, calibration and logit geometry | Direct LS/calibration overlap | High | https://arxiv.org/abs/1906.02629 |
| Mukhoti et al., *Calibrating Deep Neural Networks using Focal Loss* | NeurIPS 2020 | Focal-loss calibration plus TS | Simpler calibration-aware training control | High | https://arxiv.org/abs/2002.09437 |
| Krishnan and Tickoo, *Improving model calibration with accuracy versus uncertainty optimization* | NeurIPS 2020 | Correctness-aware AvUC loss | Alternative training-time calibration objective | High | https://arxiv.org/abs/2012.07923 |
| Karandikar et al., *Soft Calibration Objectives for Neural Networks* | NeurIPS 2021 | Differentiable soft-binning calibration losses | Direct broad calibration-objective overlap | High | https://arxiv.org/abs/2108.00106 |
| Liu et al., *The Devil is in the Margin: Margin-based Label Smoothing for Network Calibration* | CVPR 2022 | Logit-distance inequality margin + label smoothing | Strong margin/LS calibration overlap | High–Critical | https://arxiv.org/abs/2111.15430 |
| Syrykh et al., *Accurate diagnosis of lymphoma on whole-slide histopathology images using deep learning* | npj Digital Medicine 2020 | Bayesian WSI uncertainty/certainty estimation | WSI uncertainty domain overlap, not same calibration loss | Medium | https://doi.org/10.1038/s41746-020-0272-0 |
| Ahmed et al., *Failure Detection in Deep Neural Networks for Medical Imaging* | 2022 | Bayesian predictive variance and abstention | Medical failure-detection evaluation overlap | Medium | https://www.frontiersin.org/articles/10.3389/fmedt.2022.919046/full |
| Bungert et al., *Understanding Silent Failures in Medical Image Classification* | MICCAI 2023 | Confidence-score failure benchmark under shift | Threat to clinical-trust interpretation | Medium | https://arxiv.org/abs/2307.14729 |
| Cattelan and Silva, *How to Fix a Broken Confidence Estimator* | UAI 2024 | Post-hoc selective-classification confidence estimators | Required selective-prediction control | Medium | https://arxiv.org/abs/2305.15508 |
| Pignet et al., *Robust sensitivity control in digital pathology via tile score distribution matching* | MICCAI 2025 | Calibration-time WSI sensitivity control under shift | Nearby pathology reliability/deployment work | Medium | https://arxiv.org/abs/2502.20144 |

## Assessment

- Highest component threat: **Critical**.
- Overall combined-objective threat: **High**.
- No defensible novelty statement has been established.
- The exact WSI MIL factorial operating-point study remains testable, but should be framed as a bounded hypothesis rather than a new-loss claim.
- `TODO_EVIDENCE_NEEDED:` finish a dedicated recent WSI MIL calibration search and manually inspect any close papers before novelty positioning.

## Decision

`NARROW_CLAIM_AND_RUN_BOUNDED_PROXY`

The proxy may test whether the combination has empirical value beyond its known components and temperature scaling. A full run remains blocked until the governance and readiness gates pass.
