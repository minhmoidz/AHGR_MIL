# Research Plan: Support-Aware Model Comparisons and Rankings

**Project Title:** When Can We Trust Model Rankings? Support-Aware Evaluation of Pathology Foundation Models  
**Conference Target:** SoICT 2026  
**Date:** September 11, 2026  
**Status:** Frozen Protocol (Pre-experimental declaration)

---

## 1. Scientific Motivation & Core Questions

Observational pathology benchmarks frequently exhibit severe support deficiency: key combinations of source acquisition sites and diagnostic labels are missing from the evaluation registry ($n_{s,y}=0$). Prior work (including CABV v1–v5) focused on certifying empirical support and computing wide marginal accuracy bounds $[L_m, U_m] = [L_m, L_m + \omega]$ for each model $m$.

However, in practical machine learning benchmarking, the central question is **comparative selection**:
> *"When a benchmark lacks site--label cells, which claims that Model A outperforms Model B can be trusted, which claims are fundamentally unresolved, and how does naive ranking distort model selection?"*

This research shifts the focus from passive identification reporting to **active, support-aware comparative decision-making**.

---

## 2. Formal Hypotheses

- **Hypothesis 1 (H1 — Naive Vulnerability):** Standard benchmark practices that compare models using naive pooled accuracy $\Delta_{\text{pooled}}(A, B)$ or renormalized observed-support accuracy $\Delta_{\text{std}}(A, B)$ produce an unacceptable rate of **false superiority declarations** (claiming $A \succ B$ when under the true full target distribution, $B$ is superior or equivalent).
- **Hypothesis 2 (H2 — Bound Safety):** The proposed support-aware pairwise identification bounds $[\bar{\Delta}_{\mathcal{O}} - \omega, \bar{\Delta}_{\mathcal{O}} + \omega]$ guarantee $0\%$ false superiority declarations for any declared target $Q$ within the completion class $\mathcal{C}(P)$ on fixed evaluation collections.
- **Hypothesis 3 (H3 — Paired Efficiency):** Direct paired comparison on shared evaluation units yields strictly tighter decision properties (lower selection regret and narrower candidate sets) than independent Minkowski subtraction of marginal bounds $[L_A - U_B, U_A - L_B]$ under correlated model errors.
- **Hypothesis 4 (H4 — Budgeted Acquisition Efficiency):** When budget is available to acquire missing site--label combinations, a decision-focused policy prioritizing unresolved pairs with high target mass resolves model rankings at substantially lower sample cost than uniform or random sampling.

---

## 3. Evaluation Benchmarks & Models

### Benchmark 1: TCGA-Lung Subtyping (Patient-Level Whole-Slide Imaging)
- **Cohort:** 946 patients across 68 Tissue Source Sites (TSS), binary subtyping: Lung Adenocarcinoma (LUAD, $y=0$) vs. Lung Squamous Cell Carcinoma (LUSC, $y=1$).
- **Partition:** 5-fold cross-validation with patient-disjoint splits.
- **Support Characteristics:** 136 total cells ($68 \text{ TSS} \times 2 \text{ labels}$). Global registry has 68 observed cells and 68 empty cells ($\omega_{\text{reg}} = 0.500$). Fold test sets have missing target mass $\omega_k \in [0.603, 0.647]$ with patient-weighted mean $\omega_{\text{OOF}} = 0.628$.
- **Paired Models Evaluated:**
  1. `MIL-A`: Hierarchical Mamba-based Multiple Instance Learning.
  2. `MIL-B`: Instance-Entropy Reweighted Mamba-based Multiple Instance Learning.
  3. `Mean-Logistic`: Linear logistic probe on mean-pooled slide features.
  4. `TSS-Only`: Majority vote baseline based purely on TSS metadata lookup.
- **Pairing Guarantee:** 100% paired (all models evaluated on the identical 946 patients with identical fold assignments).

### Benchmark 2: PathoROB-Camelyon (Patch-Level Foundation Representations)
- **Cohort:** 22,402 patches from 97 whole-slide images across 5 clinical centres, binary classification (Tumor vs. Normal).
- **Partition:** Frozen benchmark reference partition (11,224 train / 5,719 val / 5,459 reference test patches).
- **Support Characteristics:** 10 total cells ($5 \text{ centres} \times 2 \text{ labels}$). All 10 cells observed in full reference ($\omega=0$). Controlled missingness generated via 427 combinatorial masks (hiding 1, 2, 3, or 5 cells).
- **Paired Models Evaluated:**
  1. `ResNet-50`: Standard supervised ImageNet-pretrained baseline encoder.
  2. `Phikon`: Pathology-specific Vision Transformer foundation model.
- **Pairing Guarantee:** Evaluated on shared reference patches across all 427 mask conditions.

---

## 4. Missingness Simulation & Evaluation Regimes

To test robustness against varying missing support topologies, we evaluate across 4 distinct mechanisms:
1. **Combinatorial Masking (Controlled):** All $\binom{10}{k}$ cell drop masks for $k \in \{1, 2, 3, 5\}$ on PathoROB-Camelyon (427 total masks).
2. **Rare-Cell Starvation:** Progressively removing cells with $n_{s,y} < \tau$ for $\tau \in \{5, 10, 20\}$.
3. **Site-Dependent Missingness:** Removing entire acquisition centers from evaluation to simulate unrepresented hospital cohorts.
4. **Domain Coarsening ($D_0 \to D_1$):** Comparing decisions under fine TSS resolution ($|\mathcal{S}|=68$) vs. coarse regional centers ($|\mathcal{S}|=14$).

---

## 5. Decision Rules & Comparison Baselines

For any pair of models $(A, B)$ on declared target $Q$ with practical equivalence margin $\delta \ge 0$:

### Baselines:
1. **Pooled Accuracy Comparison:**
   $$\text{Declare } A \succ B \iff \text{Acc}_{\text{pooled}}(A) - \text{Acc}_{\text{pooled}}(B) > \delta$$
2. **Renormalized Standardized Comparison:**
   $$\text{Declare } A \succ B \iff \Delta_{\mathcal{O},\text{renorm}}(A, B) > \delta$$
3. **Separate Marginal Bounds Subtraction:**
   $$[L_A, U_A] \ominus [L_B, U_B] = [L_A - U_B, U_A - L_B]$$
   $$\text{Declare } A \succ B \iff L_A - U_B > \delta$$
4. **Proposed Direct Paired Bounds:**
   $$\Delta_Q(A, B) \in [\bar{\Delta}_{\mathcal{O}} - \omega, \bar{\Delta}_{\mathcal{O}} + \omega]$$
   $$\text{Declare } A \succ B \iff \bar{\Delta}_{\mathcal{O}} - \omega > \delta$$
   $$\text{Declare } B \succ A \iff \bar{\Delta}_{\mathcal{O}} + \omega < -\delta$$
   $$\text{Otherwise: Declare UNRESOLVED}$$
5. **Full-Reference Oracle Truth:**
   $$\Delta_Q^*(A, B) = \sum_{c \in \mathcal{T}} Q(c) \bar{D}_c^*$$

---

## 6. Primary Evaluation Metrics

1. **False Superiority Declaration Rate (FSDR):**
   $$\text{FSDR} = \frac{\sum_{(A,B)} \mathbb{I}\{\text{Decided } A \succ B \text{ and } \Delta_Q^*(A,B) \le 0\}}{\sum_{(A,B)} \mathbb{I}\{\text{Decided } A \succ B\}}$$
   *(Target: 0.00 for support-aware bounds; naive methods expected to exceed 0.20).*
2. **Resolution Rate (RR):**
   $$\text{RR} = \frac{\text{Number of Resolved Pairs }(A \succ B \text{ or } B \succ A)}{\text{Total Evaluated Pairs}}$$
3. **Selection Regret (SR):**
   If an algorithm selects model $\hat{M} = \arg\max_{M} \text{Score}(M)$, the regret relative to oracle best $M^*$ under target $Q$ is:
   $$\text{Regret} = \text{Acc}_Q^*(M^*) - \text{Acc}_Q^*(\hat{M})$$
4. **Empirical Bound Coverage:**
   Fraction of evaluation configurations where $[\text{Lower}, \text{Upper}]$ contains $\Delta_Q^*(A, B)$.
5. **Mean Interval Width:**
   Average width of the comparative bound across conditions.

---

## 7. Compute Budget & Execution Protocol

- All experiments run on local CPU/GPU infrastructure without network dependency.
- Fixed random seeds: Seeds 42, 100, 2026 for synthetic noise and bootstrap checks.
- Pre-registered evaluation scripts with structured JSON/CSV logging.
- **Go / No-Go Decision Gate:** If Stage 3 Pilot shows that support-aware bounds abstain 100% of the time across all reasonable margins ($\text{RR}=0$), the paper will honestly pivot to an impossibility/trade-off theorem rather than claiming false empirical dominance.
