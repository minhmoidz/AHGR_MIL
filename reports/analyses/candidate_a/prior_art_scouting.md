# Candidate A Prior-Art Scouting & Novelty Defense Report

Date: 2026-07-22  
Evaluator: Research OS — Stage 16  
Scope: Prior-art check for WSI MIL Calibration, Selective Prediction, and Protocol Auditing  

## 1. Domain Scouting Summary

| Domain / Topic | Key Prior Work | Focus & Setting | Distinction / Differentiation | Threat Level |
|---|---|---|---|---|
| **WSI MIL Calibration** | Guo et al. (ICML 2017), Thulasidasan et al. (NeurIPS 2019) | Post-hoc temperature scaling and label smoothing for general CNNs/transformers. | Prior work evaluates single-image classifiers. We provide fold-isolated validation temperature scaling specifically tailored to bag-level WSI MIL architectures under multi-protocol separation. | **Low** |
| **Selective Classification & Abstention** | Geifman & El-Yaniv (NeurIPS 2017, 2019), El-Yaniv et al. | Selective risk-coverage curves (AURC) for standard image classification. | Most WSI MIL papers report only AUROC/AUPRC. We evaluate selective risk at predeclared coverage levels (70%, 80%, 90%, 95%) on WSI bags across 7 baseline architectures. | **Low** |
| **Conformal Prediction in Pathology** | Stutz et al. (MICCAI 2023), Lu et al. (Nature BME 2021) | Set-based coverage guarantees for patch/slide pathology. | Conformal sets guarantee marginal coverage for multiclass tasks; our contribution evaluates selective risk vs coverage trade-offs and protocol-induced miscalibration across MIL aggregators. | **Medium** |
| **MIL Aggregation & Routing** | Ilse et al. (ICML 2018), Lu et al. (Nature Biomedical Engineering 2021), Zhang et al. (CVPR 2022) | Attention-MIL, TransMIL, DSMIL, ACMIL, MambaMIL architectures. | Prior work proposes new bag aggregation blocks. Candidate A is explicitly **not** another MIL aggregator; it is a protocol-separated evaluation and selective reliability contract for WSI MIL. | **None** |
| **Protocol Audits & Data Provenance** | Reinke et al. (Nature Methods 2024), Eisenmann et al. (MICCAI 2023) | Metrics and validation pitfalls in biomedical image analysis. | We apply strict protocol separation (Direct, P1, P5, P6) to prove that unseparated evaluations confound protocol artifacts with model reliability rankings. | **None** |

## 2. Novelty Defense & Contribution Position

Candidate A does **not** claim a new aggregation architecture or broad SOTA superiority. Its contribution is positioned as:

> **Protocol-Aware Selective Reliability Evaluation for WSI MIL**
>
> 1. **Protocol Separation**: Demonstrates that model reliability rankings vary drastically depending on protocol family (Direct vs P1/P5/P6), isolating protocol effects from model effects.
> 2. **Validation-Only Calibration**: Establishes strict per-fold validation temperature scaling without test set label leakage, proving that TCGA-ESCA reliability gains for Ours-GMMamba persist after proper scaling.
> 3. **Predeclared Risk-Coverage Benchmarking**: Benchmarks 7 WSI MIL methods at 70%, 80%, 90%, and 95% coverage levels without threshold cherry-picking.

## 3. Threat Assessment Outcome

- **Closest Prior Work**: Geifman & El-Yaniv (Selective Classification) + Guo et al. (Temperature Scaling).
- **Collision Risk**: None (no prior work provides a protocol-separated selective reliability audit for WSI MIL across Mamba, Transformer, and Attention MIL backbones).
- **Novelty Defense Status**: **DEFENSIBLE (Passes Gate Condition A4)**.
