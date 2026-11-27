# Method Specification: Support-Aware Pairwise Model Comparison & Ranking

**Document Version:** 1.0 (Revision v6)  
**Date:** September 11, 2026  

---

## 1. Problem Formulation & Estimand

Let $\mathcal{X}$ denote the representation space, $\mathcal{Y} = \{0, 1, \dots, K-1\}$ the label space, and $\mathcal{S}$ the declared site/acquisition proxy space (e.g. TCGA TSS codes or clinical centre IDs). Each sample is a tuple $(X, S, Y)$.

### 1.1 The Declared Target $Q$
A target evaluation distribution $Q$ is a declared probability mass function on a target domain universe $\mathcal{T} \subseteq \mathcal{S} \times \mathcal{Y}$ such that $\sum_{(s,y) \in \mathcal{T}} Q(s,y) = 1$.
- **Standardization Target (Label-Uniform):** $Q_{\text{std}}(s,y) = \frac{1}{|\mathcal{S}| \cdot K}$ for all $(s,y) \in \mathcal{S} \times \mathcal{Y}$.
- **Empirical Reference Target:** $Q_{\text{ref}}(s,y) = \frac{n_{s,y}}{N}$.

### 1.2 Observed Data Law and Full-Data Extension
Let $P_{SY}$ denote the marginal distribution on site--label cells in the observational benchmark registry, and let $\mathcal{O} = \{(s,y) \in \mathcal{T}: n_{s,y} > 0\}$ denote the **empirical support**.
When the declared target $Q$ assigns non-zero mass to cells where $n_{s,y} = 0$, the observational data law $P$ possesses no conditional distribution $P(X \mid S=s, Y=y)$.

We formalize evaluation via a **completion class** $\mathcal{C}(P)$ of conditional kernels $K = \{K_{s,y}: (s,y) \in \mathcal{T}\}$ satisfying:
$$K_{s,y} = K_{s,y}^P \quad \text{for all } (s,y) \in \mathcal{O}$$
For any fixed classifier $f: \mathcal{X} \to \mathcal{Y}$, its target accuracy under completion $K$ is:
$$\text{Acc}_Q(f; K) = \sum_{(s,y) \in \mathcal{T}} Q(s,y) \int \mathbb{I}\{f(x) = y\} \, dK_{s,y}(x)$$

### 1.3 The Pairwise Comparative Estimand
For two frozen classifiers $A, B: \mathcal{X} \to \mathcal{Y}$, the comparative accuracy difference under target $Q$ and completion $K$ is:
$$\Delta_Q(A, B; K) = \text{Acc}_Q(A; K) - \text{Acc}_Q(B; K) = \sum_{(s,y) \in \mathcal{T}} Q(s,y) \int \left(\mathbb{I}\{A(x)=y\} - \mathbb{I}\{B(x)=y\}\right) \, dK_{s,y}(x)$$

---

## 2. Derivation of Pairwise Identification Bounds

### 2.1 Paired Unit Differences
On any evaluation unit $i \in \mathcal{O}$ with true label $Y_i$ and representations $X_i$, define the paired score difference:
$$D_i = \mathbb{I}\{A(X_i) = Y_i\} - \mathbb{I}\{B(X_i) = Y_i\} \in \{-1, 0, 1\}$$
For each observed cell $c = (s,y) \in \mathcal{O}$ containing $n_c$ units:
$$\bar{D}_c = \frac{1}{n_c} \sum_{i \in c} D_i \in [-1, 1]$$
The observed target-weighted difference is:
$$\bar{\Delta}_{\mathcal{O}} = \sum_{c \in \mathcal{O}} Q(c) \bar{D}_c$$
and the missing target mass is:
$$\omega = \sum_{c \in \mathcal{T} \setminus \mathcal{O}} Q(c) = 1 - \sum_{c \in \mathcal{O}} Q(c)$$

### 2.2 Theorem: Sharp Pairwise Identified Envelope
**Theorem 1 (Pairwise Identification Bounds):**
Under the unrestricted completion class $\mathcal{C}_{\text{unrestricted}}(P)$ where missing cell kernels are variation-independent and unconstrained:
$$\Delta_Q(A, B; K) \in [\bar{\Delta}_{\mathcal{O}} - \omega, \bar{\Delta}_{\mathcal{O}} + \omega]$$
Furthermore, this interval is sharp: for any $\nu \in [\bar{\Delta}_{\mathcal{O}} - \omega, \bar{\Delta}_{\mathcal{O}} + \omega]$, there exists a valid completion kernel $K^* \in \mathcal{C}_{\text{unrestricted}}(P)$ such that $\Delta_Q(A, B; K^*) = \nu$.

*Proof:*
Decompose $\Delta_Q(A, B; K)$ into observed and missing components:
$$\Delta_Q(A, B; K) = \sum_{c \in \mathcal{O}} Q(c) \bar{D}_c + \sum_{c \notin \mathcal{O}} Q(c) \delta_c(K)$$
where $\delta_c(K) = \int (\mathbb{I}\{A(x)=y_c\} - \mathbb{I}\{B(x)=y_c\}) dK_c(x)$.
Since indicator functions take values in $\{0, 1\}$, their difference is bounded: $-1 \le \delta_c(K) \le 1$.
Taking the infimum and supremum over all completions:
$$\inf_{K} \sum_{c \notin \mathcal{O}} Q(c) \delta_c(K) = -\sum_{c \notin \mathcal{O}} Q(c) = -\omega$$
$$\sup_{K} \sum_{c \notin \mathcal{O}} Q(c) \delta_c(K) = +\sum_{c \notin \mathcal{O}} Q(c) = +\omega$$
Attainability follows by constructing Dirac mass kernels placing $X$ in regions where $(A(X)=y_c, B(X) \ne y_c)$ or vice versa. $\blacksquare$

### 2.3 Comparison with Independent Marginal Subtraction
Let $[L_A, L_A + \omega]$ and $[L_B, L_B + \omega]$ be the individual marginal accuracy bounds of $A$ and $B$, where $L_A = \sum_{c \in \mathcal{O}} Q(c) \bar{A}_c$ and $L_B = \sum_{c \in \mathcal{O}} Q(c) \bar{B}_c$.
The Minkowski difference of these intervals is:
$$[L_A, L_A + \omega] \ominus [L_B, L_B + \omega] = [L_A - (L_B + \omega), (L_A + \omega) - L_B] = [(L_A - L_B) - \omega, (L_A - L_B) + \omega]$$
Because $\bar{\Delta}_{\mathcal{O}} = \sum_{c \in \mathcal{O}} Q(c) (\bar{A}_c - \bar{B}_c) = L_A - L_B$, the centers and widths under unconstrained missingness are algebraically identical.

**Proposition 2 (Tighter Bounds Under Concordance):**
Suppose $A$ and $B$ have bounded discrepancy on unobserved cells, such that $\mathbb{P}(A(X) \ne B(X) \mid c) \le \rho_c \le 1$. Then:
$$\Delta_Q(A, B; K) \in \left[ \bar{\Delta}_{\mathcal{O}} - \sum_{c \notin \mathcal{O}} Q(c) \rho_c, \bar{\Delta}_{\mathcal{O}} + \sum_{c \notin \mathcal{O}} Q(c) \rho_c \right]$$
which has strictly narrower width $2 \sum_{c \notin \mathcal{O}} Q(c) \rho_c < 2\omega$ whenever $\rho_c < 1$.

**Proposition 3 (Variance Reduction Under Pairing):**
On the observed support $\mathcal{O}$, the sampling variance of the paired difference satisfies:
$$\mathbb{V}(\bar{\Delta}_{\mathcal{O}}) = \sum_{c \in \mathcal{O}} \frac{Q(c)^2}{n_c} \left( \sigma_{A,c}^2 + \sigma_{B,c}^2 - 2 \text{Cov}_c(A, B) \right)$$
Whenever models make correlated predictions ($\text{Cov}_c(A, B) > 0$), $\mathbb{V}(\bar{\Delta}_{\mathcal{O}}) < \mathbb{V}(\bar{A}_{\mathcal{O}}) + \mathbb{V}(\bar{B}_{\mathcal{O}})$, guaranteeing strictly tighter statistical confidence bands than independent two-sample comparison.

---

## 3. Decision Rules & Dominance Graphs

### 3.1 Pairwise Decision Rule
Given a practical equivalence margin $\delta \ge 0$ (default $\delta = 0.0$ for strict dominance, or $\delta = 0.01$ for practical clinical superiority):
$$\text{Decision}(A, B) = \begin{cases}
A \succ B & \text{if } \text{LowerBound}(\Delta_Q(A, B)) > \delta \\
B \succ A & \text{if } \text{UpperBound}(\Delta_Q(A, B)) < -\delta \\
\text{UNRESOLVED} & \text{otherwise (i.e. } 0 \in [\text{Lower} - \delta, \text{Upper} + \delta]\text{)}
\end{cases}$$

### 3.2 Dominance Graph and Non-Dominated Candidate Set
For a collection of $M$ candidate models $\mathcal{M} = \{M_1, \dots, M_M\}$:
1. Construct directed graph $\mathcal{G} = (\mathcal{M}, \mathcal{E})$ with edge $(M_i \to M_j) \in \mathcal{E} \iff M_i \succ M_j$.
2. Compute the **Non-Dominated Candidate Set** $\mathcal{M}^*$:
   $$\mathcal{M}^* = \{M_i \in \mathcal{M} : \text{in-degree}(M_i) = 0\}$$
3. A benchmark supports a unique top recommendation if and only if $|\mathcal{M}^*| = 1$ and $M^* \succ M_j$ for all $j \ne *$.
   If $|\mathcal{M}^*| > 1$, the benchmark **refuses to declare a single winner**, preventing false deployment decisions.

---

## 4. Algorithmic Implementation Architecture

The core engine is implemented in `soict_siteconfound/pairwise_bounds_engine.py`:
- `pairwise_difference_bounds(df_a, df_b, target_q, id_col, label_col, cell_col, ...)`
- `evaluate_model_collection(models_dict, target_q, margin=0.0)`
- `compute_decision_metrics(declared_dominance, oracle_dominance)`
- `dominance_graph_analysis(models_dict, target_q, margin=0.0)`
