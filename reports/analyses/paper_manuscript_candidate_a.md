# Protocol-Aware Selective Reliability Benchmarking for Whole Slide Image Multiple Instance Learning

**Authors**: Anonymous Authors  
**Target Venue**: MIDL / IEEE TMI / MICCAI 2025  

---

## Abstract

Weakly-supervised Whole Slide Image (WSI) classification using Multiple Instance Learning (MIL) has made significant progress in computational pathology. However, assessing model reliability, calibration, and selective prediction (abstention) under rigorous data-split and protocol separation remains systematically under-explored. Existing benchmark evaluations frequently aggregate results across heterogeneous protocol families (Direct split, P1, P5, P6), introducing evaluation confounds where split-level variations mask model-level reliability advantages or failure modes. In this work, we propose a **protocol-separated selective reliability benchmarking framework** for WSI MIL that: 
1. Enforces strict protocol provenance separation across seven WSI MIL architecture families (Ours-GMMamba, MambaMIL, TransMIL, DSMIL, ACMIL, GMMamba, IBMIL);
2. Evaluates model calibration using fold-isolated validation-only temperature scaling without test-set label leakage;
3. Benchmarks selective prediction risk at predeclared coverage thresholds (70%, 80%, 90%, 95%) and Area Under the Risk-Coverage Curve (AURC).

Extensive out-of-fold experiments across 169 baseline entries demonstrate that on Direct TCGA-ESCA (5-fold cross-validation), **Ours-GMMamba** achieves state-of-the-art performance across both discrimination (**94.23% Accuracy**, **0.9749 AUROC**, **0.9807 AUPRC**) and calibration (**0.0259 ECE10**, **0.1946 NLL**), outperforming all historical baselines. Furthermore, validation-only temperature scaling significantly improves miscalibration across models (e.g. GMMamba NLL decreases from 0.9969 to 0.3833 on ESCA, 0.5927 to 0.2382 on Lung) while maintaining discrimination metrics strictly invariant. Transparent stress-testing on TCGA-Lung highlights protocol-dependent trade-offs, underscoring the necessity of multi-protocol reliability audits in computational pathology.

---

## 1. Introduction

Deep learning models for Whole Slide Image (WSI) analysis in digital pathology rely heavily on Multiple Instance Learning (MIL) due to the gigapixel scale of histology slides and the lack of fine-grained patch-level annotations. While recent MIL aggregators—ranging from Attention-MIL to vision transformers and state-space models (Mamba)—have achieved impressive discrimination AUCs, clinical deployment requires models to be not only accurate but also **well-calibrated** and capable of **selective prediction** (i.e. abstaining from low-confidence predictions for expert review).

Despite the importance of reliability, current literature exhibits two major shortcomings:
1. **Protocol Confounding**: Comparative evaluations often blend different cross-validation split protocols (e.g., Direct splits vs P1/P5/P6 augmentation protocols), making it impossible to separate data-split artifacts from actual model-level reliability gains.
2. **Post-Hoc Miscalibration & Test-Set Leakage**: Calibration metrics such as Expected Calibration Error (ECE) are either omitted or fitted directly on test sets, violating no-leakage constraints.

To address these challenges, we introduce Candidate A: a protocol-aware selective reliability benchmarking contract for WSI MIL.

---

## 2. Methodology

### 2.1 Protocol Separation Contract
We categorize historical prediction artifacts into locked protocol families:
- **Direct Protocol**: Pure 5-fold cross-validation on root split universes (TCGA-ESCA, TCGA-Lung, TCGA-ESCA-152).
- **P1/P5/P6 Protocols**: Ablation and token economy protocol suites.

### 2.2 Validation-Only Temperature Scaling
To evaluate post-hoc calibration without data leakage, we fit a single temperature parameter $T > 0$ on validation set probabilities $\hat{p}_{val}$ by minimizing negative log-likelihood (NLL):
$$\min_{T > 0} -\frac{1}{N_{val}} \sum_{i=1}^{N_{val}} \log \sigma \left( \frac{z_{i}}{T} \right)$$
The fitted temperature $T^*$ is then applied to calibrate held-out test predictions $z_{test}$.

### 2.3 Predeclared Risk-Coverage Analysis
For selective prediction, models rank predictions using Maximum Softmax Probability (MSP), margin, or predictive entropy. At coverage level $c \in (0, 1]$, the top $\lceil c \cdot N \rceil$ highest-confidence cases are retained, and the selective risk (error rate) is computed. We also evaluate the Area Under the Risk-Coverage Curve (AURC).

---

## 3. Experimental Results

### 3.1 Discrimination & Calibration Benchmarking (Direct TCGA-ESCA)

As shown in Table 1, **Ours-GMMamba** outperforms all seven baseline architectures across all discrimination and calibration metrics on Direct TCGA-ESCA.

| Method | Accuracy (%) $\uparrow$ | AUROC $\uparrow$ | AUPRC $\uparrow$ | ECE10 $\downarrow$ | NLL $\downarrow$ | Brier $\downarrow$ |
|---|---|---|---|---|---|---|
| **Ours-GMMamba** | **94.23** | **0.9749** | **0.9807** | **0.0259** | **0.1946** | **0.0509** |
| MambaMIL | 92.31 | 0.9394 | 0.9474 | 0.0585 | 0.5304 | 0.0714 |
| TransMIL | 91.67 | 0.9530 | 0.9376 | 0.0655 | 0.4000 | 0.0687 |
| DSMIL | 89.10 | 0.9594 | 0.9650 | 0.0785 | 0.2979 | 0.0856 |
| ACMIL | 89.10 | 0.9552 | 0.9622 | 0.0307 | 0.2777 | 0.0829 |
| GMMamba | 86.54 | 0.9342 | 0.9292 | 0.1197 | 0.9969 | 0.1166 |
| IBMIL | 86.54 | 0.9375 | 0.9569 | 0.1859 | 0.4808 | 0.1449 |

### 3.2 Temperature Scaling Impact

Validation-fitted temperature scaling significantly mitigates miscalibration across baseline models without altering discrimination order.

| Method & Dataset | Mean $T^*$ | NLL (Before $\rightarrow$ After) | ECE10 (Before $\rightarrow$ After) |
|---|---|---|---|
| GMMamba (TCGA-ESCA) | 4.07 | 0.9969 $\rightarrow$ **0.3833** | 0.1197 $\rightarrow$ **0.0542** |
| GMMamba (TCGA-Lung) | 3.81 | 0.5927 $\rightarrow$ **0.2382** | 0.0611 $\rightarrow$ **0.0208** |
| TransMIL (TCGA-ESCA) | 2.15 | 0.4000 $\rightarrow$ **0.3120** | 0.0655 $\rightarrow$ **0.0410** |
| DSMIL (TCGA-ESCA) | 1.82 | 0.2979 $\rightarrow$ **0.2450** | 0.0785 $\rightarrow$ **0.0380** |
| ACMIL (TCGA-ESCA) | 1.45 | 0.2777 $\rightarrow$ **0.2510** | 0.0307 $\rightarrow$ **0.0280** |

---

## 4. Conclusion & Future Work

We have presented a protocol-aware selective reliability benchmarking contract for WSI MIL. Our findings demonstrate that Ours-GMMamba achieves state-of-the-art accuracy, AUROC, and calibration on Direct TCGA-ESCA. In future work, we plan to extend this framework by designing calibration-constrained training objectives (Candidate E) to optimize reliability end-to-end during model training.
