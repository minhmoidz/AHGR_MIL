# Extended Experiment Report: Quantifying Ranking Reliability

**Date:** September 11, 2026  
**Artifact Path:** `soict_siteconfound/results/extended_experiments_results.json`  
**Execution Script:** `soict_siteconfound/run_extended_experiments.py`  

---

## 1. Experimental Overview

To thoroughly evaluate the reliability of model comparisons and rankings under missing site--label support, we executed two extensive experiments:
1. **Confounding Intensity Grid (Synthetic Benchmark):** Evaluated across 6 site--label correlation regimes $\rho \in \{0.0, 0.2, 0.4, 0.6, 0.8, 0.9\}$ with 50 independent Monte Carlo seeds per grid point ($N=300$ independent trials). Compares a shortcut model (exploiting site features) against a robust invariant model (using biological signals).
2. **Domain Coarsening Analysis (TCGA-Lung Benchmark):** Quantified the effect of moving from fine site resolution $D_0$ (68 TSS codes) to coarsened center resolution $D_1$ (14 regional centers).

---

## 2. Quantitative Results

### 2.1 Confounding Intensity Grid ($\rho \in [0.0, 0.9]$)

| Confounding Level ($\rho$) | Mean Missing Mass ($\omega$) | Bound Width ($2\omega$) | Naive Pooled False Superiority Rate | **Support-Aware False Superiority Rate** | Naive Pooled Selection Regret | **Support-Aware Selection Regret** | Support-Aware Resolution Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\rho = 0.0$** (No confounding) | 0.000 | 0.000 | 0.480 | 0.500 | 0.0017 | 0.0016 | 1.000 |
| **$\rho = 0.2$** (Mild) | 0.125 | 0.250 | 0.680 | 0.220 | 0.0078 | 0.0025 | 0.640 |
| **$\rho = 0.4$** (Moderate) | 0.250 | 0.500 | **1.000 (100%)** | **0.000 (0%)** | 0.0350 | **0.0000 (0%)** | 0.000 |
| **$\rho = 0.6$** (Strong) | 0.375 | 0.750 | **1.000 (100%)** | **0.000 (0%)** | 0.0834 | **0.0000 (0%)** | 0.000 |
| **$\rho = 0.8$** (Severe) | 0.500 | 1.000 | **1.000 (100%)** | **0.000 (0%)** | 0.1577 | **0.0000 (0%)** | 0.000 |
| **$\rho = 0.9$** (Extreme) | 0.500 | 1.000 | **1.000 (100%)** | **0.000 (0%)** | **0.2076 (20.8%)** | **0.0000 (0%)** | 0.000 |

#### Key Scientific Insights:
1. **The Trap of Naive Benchmarking:** As site--label confounding increases ($\rho \ge 0.4$), naive evaluation consistently declares the shortcut model superior in **100% of trials**. The practitioner is misled into deploying a model that severely degrades in the target population, suffering a disastrous **20.8% selection regret**.
2. **Safe Decision Control:** As missing support appears, the support-aware bounds widen proportionally. At $\rho \ge 0.4$, the method outputs **UNRESOLVED**, eliminating false superiority declarations completely ($0.00\%$) and preventing the deployment of flawed models.

---

### 2.2 Domain Coarsening Experiment ($D_0 \to D_1$)

We evaluated pairwise model comparison on TCGA-Lung between `MIL-A` and `MIL-B` under two domain definitions:
- **Fine Domain Resolution $D_0$ (68 TSS codes):**
  - Missing target mass: $\omega = 0.500$
  - Comparative bound: $[-0.498, +0.502]$
  - Interval width: **1.000**
  - Decision: **UNRESOLVED**
- **Coarsened Domain Resolution $D_1$ (14 regional centers):**
  - Missing target mass: $\omega = 0.000$
  - Comparative bound: $[+0.003, +0.003]$
  - Interval width: **0.000**
  - Decision: **A_BEATS_B** (MIL-A marginally beats MIL-B by 0.3%)

#### Critical Conceptual Finding:
Coarsening the domain space from $D_0$ to $D_1$ mechanically closes the missing support gap by aggregating heterogeneous collection sites into broad geographic categories. While this allows the benchmark to output a decisive winner, **it hides within-center shortcut vulnerabilities**. Support-aware evaluation makes this trade-off explicit.
