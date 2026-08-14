# Canonical Evaluation Protocol

This document defines the authoritative numerical evaluation protocol for all HIER-MIL diagnostic and benchmarking runs.

---

## 1. Primary Scoring & Logit-First Policy

- **Raw Logit Storage**: Every inference pass must output raw logits $(z_0, z_1)$.
- **Primary Slide Score**:
  $$m_{\text{pred}} = z_1 - z_0$$
  $m_{\text{pred}}$ is the unconstrained margin score used as the primary ranking score for slide-level AUROC evaluation.
- **Rationale**: AUROC is a rank-based metric. $m_{\text{pred}}$ is strictly monotonic with respects to binary softmax probability but completely immune to floating-point probability saturation (clamping to $0.0$ or $1.0$).

---

## 2. Float64 Probability Derivation Policy

Whenever probabilities are required (for patient-level aggregation, Brier score, NLL, ECE, or calibration curves):
- Raw logits $(z_0, z_1)$ MUST be converted to `float64` prior to computing softmax:
  $$p_1^{(\text{f64})} = \text{softmax}\left(\begin{bmatrix} z_0 \\ z_1 \end{bmatrix}_{\text{float64}}\right)_1 = \frac{e^{z_1}}{e^{z_0} + e^{z_1}}$$
- **Prohibition**: Primary publication metrics must NOT be computed directly from `float32` softmax outputs stored during training loops.

---

## 3. Patient-Level Aggregation Lock

- **Aggregation Formula**: For patient $P_i$ with slides $S_{i,1}, S_{i,2}, \dots, S_{i,M}$:
  $$p_{1, P_i}^{(\text{patient})} = \frac{1}{M} \sum_{j=1}^M p_1^{(\text{f64})}(S_{i,j})$$
- **Patient Binary Prediction**:
  $$\hat{y}_{P_i} = \mathbb{I}\left(p_{1, P_i}^{(\text{patient})} \ge 0.5\right)$$
- **Terminology Rule**:
  - `SLIDE-LEVEL POOLED AUROC`: AUROC computed across all $N_{\text{slides}} = 1043$ slides using $m_{\text{pred}}$ or $p_1^{(\text{f64})}$.
  - `PATIENT-LEVEL AUROC`: AUROC computed across all $N_{\text{patients}} = 946$ patients using $p_{1, P_i}^{(\text{patient})}$.
  - **NEVER** present slide-level pooled AUROC under a patient-level metric label.

---

## 4. Paired Patient Bootstrap Policy

- **Bootstrap Unit**: Patient ($946$ cluster units). Resampling with replacement across patient IDs.
- **Number of Resamples**: $N_{\text{boot}} \ge 2000$.
- **Delta Convention**:
  $$\Delta \text{Metric} = \text{Metric}_{\text{variant}} - \text{Metric}_{\text{reference}}$$
  Positive $\Delta$ indicates improvement over reference; negative $\Delta$ indicates performance degradation.
