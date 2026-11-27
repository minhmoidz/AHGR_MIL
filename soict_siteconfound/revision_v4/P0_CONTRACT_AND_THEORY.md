# P0 Contract, Formal Theory, and Domain Coarsening Counterexample

**Date:** 2026-09-06  
**Scope:** Closing all P0 items for the SOICT 2026 revision (round 6 / revision_v4)

---

## 1. Mathematical Formalism: Population vs. Empirical Support

### 1.1 Full-Data Object and Population Support
Let $P$ denote the true population data-generating distribution over $(S, X, Y) \in \mathcal{S} \times \mathcal{X} \times \mathcal{Y}$.
- **Population support:** $\mathcal{O}_P = \{(s, y) \in \mathcal{S} \times \mathcal{Y} : P(S=s, Y=y) > 0\}$.
- For any cell $c = (s, y) \in \mathcal{O}_P$, the conditional law $P(X \mid S=s, Y=y)$ is well-defined, pinning down the population cell risk:
  $$r_f(s, y) = \mathbb{E}_P[\ell(f(X), y) \mid S=s, Y=y]$$
- For a cell $c = (s^*, y^*) \notin \mathcal{O}_P$, the event $\{S=s^*, Y=y^*\}$ has probability zero under $P$. The observed law $P$ places no constraint on the conditional distribution of $X$ at $c$. A compatible full-data completion $\tilde{P}$ is any probability measure that agrees with $P$ on $\mathcal{O}_P$ and specifies an arbitrary probability kernel $K_{s^*, y^*}$ over $\mathcal{X}$.

### 1.2 Empirical Sample Support
In any finite sample of size $n$, the empirical support is:
$$\mathcal{O}_n = \{(s, y) \in \mathcal{S} \times \mathcal{Y} : n_{s, y} > 0\}$$
- Absence from $\mathcal{O}_n$ means the cell is **empirically unobserved**. It does NOT prove that $P(s, y) = 0$ (a structural zero).
- CABV directly audits $\mathcal{O}_n$. The empirical missing target mass:
  $$\omega_n = \sum_{(s, y) \notin \mathcal{O}_n} Q(s, y)$$
  is an exact property of the finite registry and declared target $Q$. Treating $\omega_n$ as population non-identification width requires the inferential assumption that $\mathcal{O}_n = \mathcal{O}_P$.

### 1.3 Achievable Range and Sharpness
For any cell $c = (s^*, y^*)$ with $Q(c) > 0$ and $c \notin \mathcal{O}_P$, define the **achievable range**:
$$A_{f, \ell}(c) = \Big\{ \mathbb{E}_{K}[\ell(f(X), y^*)] : K \in \mathcal{P}(\mathcal{X}) \text{ compatible with } (S, Y) = c \Big\} \subseteq [0, 1]$$
- **Degenerate case (Proposition 1b failure / Corollary 1):** If $\ell(f(X), y^*)$ does not depend on $X$ given $(s^*, y^*)$ (e.g., $f(x) = g(s)$ is site-only or $f$ is constant), $A_{f, \ell}(c)$ is a single point. Hence $R_Q(f)$ is **exactly identified** without positivity.
- **Non-degenerate case (Proposition 1b):** If $A_{f, \ell}(c)$ contains at least two distinct values, there exist compatible full-data completions $\tilde{P}_1, \tilde{P}_2$ inducing different target risks $R_Q(f)$. Hence $R_Q(f)$ is **not identified**.
- **Sharpness:** The outer envelope $[L + \sum_c Q(c) a_c, L + \sum_c Q(c) b_c]$ is sharp if the family of compatible kernels across missing cells is variation-independent, so that the extreme endpoints can be achieved simultaneously. When $a_c=0, b_c=1$, this yields $[L, L + \omega]$.

---

## 2. Domain Coarsening Counterexample: Why Renaming Does Not Identify Raw Risk

### 2.1 The Proposition and Fallacy
Consider raw sites $S_{\text{raw}} \in \{a, b\}$ and labels $Y \in \{0, 1\}$.
Suppose in the observed registry:
- $(a, 0)$ is observed with conditional accuracy $0.90$. $(a, 1)$ is missing ($n_{a, 1} = 0$).
- $(b, 1)$ is observed with conditional accuracy $0.90$. $(b, 0)$ is missing ($n_{b, 0} = 0$).
Let the declared raw target $Q_{\text{raw}}$ be uniform over the 4 cells:
$$Q_{\text{raw}}(a, 0) = Q_{\text{raw}}(a, 1) = Q_{\text{raw}}(b, 0) = Q_{\text{raw}}(b, 1) = 0.25$$

The raw generic envelope is:
$$R_{Q_{\text{raw}}}(f) \in [0.25(0.9) + 0.25(0.9) + 0, 0.45 + 0.50] = [0.45, 0.95] \quad (\text{width } 0.50)$$

Now consider a coarsening map $\phi: \{a, b\} \to \{z\}$ where $z$ represents a shared institution or consortium.
The push-forward target $Q_{\text{push}}$ on $\{z\} \times \{0, 1\}$ is:
$$Q_{\text{push}}(z, 0) = Q_{\text{raw}}(a, 0) + Q_{\text{raw}}(b, 0) = 0.50$$
$$Q_{\text{push}}(z, 1) = Q_{\text{raw}}(a, 1) + Q_{\text{raw}}(b, 1) = 0.50$$

At the coarse resolution $z$, both labels are observed: label 0 comes from $a$ and label 1 comes from $b$.
The coarse plug-in accuracy is:
$$\hat{R}_{Q_{\text{push}}}(f) = 0.50(0.90) + 0.50(0.90) = 0.90 \quad (\text{point estimate, width } 0.0)$$

### 2.2 Proof that Coarsening Does NOT Identify $R_{Q_{\text{raw}}}(f)$
Consider two compatible full-data completions of the unobserved raw cell risks:
- **Completion 1:** $r_f(a, 1) = 0.10, \; r_f(b, 0) = 0.10$
  $$\implies R_{Q_{\text{raw}}}(f) = 0.25(0.90 + 0.10 + 0.10 + 0.90) = 0.50$$
- **Completion 2:** $r_f(a, 1) = 0.90, \; r_f(b, 0) = 0.90$
  $$\implies R_{Q_{\text{raw}}}(f) = 0.25(0.90 + 0.90 + 0.90 + 0.90) = 0.90$$

Both completions produce identical observed coarse conditional accuracies:
- At $(z, 0)$, all observed samples come from $a$, so $\hat{r}_f(z, 0) = \hat{r}_f(a, 0) = 0.90$.
- At $(z, 1)$, all observed samples come from $b$, so $\hat{r}_f(z, 1) = \hat{r}_f(b, 1) = 0.90$.

Thus, both completions yield coarse risk $0.90$, yet their true raw target risks differ by $0.40$ ($0.50$ vs $0.90$).
**Conclusion:** Domain coarsening does NOT identify the raw estimand. Push-forward $Q$ preserves mass, but coarse evaluation defines a **different estimand** whose conditional mixture weights generally diverge from the raw target. Equality between raw and coarse risks requires strict risk homogeneity ($r_f(a, y) = r_f(b, y)$) or exact mixture matching.

This counterexample is verified by unit test `test_domain_coarsening_counterexample_raw_target_not_identified_by_renaming` in `soict_siteconfound/test_bounds_engine.py`.

---

## 3. CABV Paper-CLI Contract Fixes

1. **CLI Registry Loading:**
   `cabv_cli.py::load_registry()` now supports `--split-col` and `--fold-col`. If present in the input CSV (or specified via arguments), `split` and `fold` columns are preserved as strings.
2. **Metadata Certificate Audit:**
   `identifiability_certificate.py::certify()` evaluates both data support and split evaluability:
   - Evaluates patient leakage across train and test partitions (`PATIENT-OVERLAP`).
   - Evaluates site recurrence across train and test partitions (`TRAIN-TEST-SITE-OVERLAP`).
   - Evaluates local pairwise contrast support (`LOCAL-CONTRAST-UNSUPPORTED`).
   - Evaluates target positivity (`TARGET-POSITIVITY-VIOLATION`).
   - Always emits `CAUSAL-IDENTIFIABILITY-NOT-ASSESSED`.
   - Records structured `split_audit` object with overlap details or explicit `NOT_ASSESSED` status.

---

## 4. Hash Discipline and Model Provenance

- **Prediction CSV Hashes:** Consumed by analysis scripts to evaluate frozen OOF predictions.
  - `results/hier_patient_oof.csv`: `2d9d3f38bac1312ba2686698a324e5852674a2942cdace034ea5242ac7412c02`
  - `results/ier_patient_oof.csv`: `3a120c37dd199537226be83849aba2bed3a9b57ddeaf2904d50886db0b2c733b`
- **Checkpoint Hashes (.pth):** Stored in `results/canonical/TCGA-Lung/{hier,ier}_seed42_fold{0-4}/best_model.pth`.
- **Disclosed Provenance Limitations:**
  - UNI2-h encoder checkpoint hash is UNKNOWN (not recorded in repo).
  - Recorded training-time hash of `IMM.py` (`63c96318...`) differs from current working tree and git commit.
  - The models are audited as frozen artifacts; historical code provenance breaks are explicitly documented in `MODEL_CARDS.md` and disclosed in manuscript Section 7.
