# Novelty Matrix: Positioning Support-Aware Model Comparison

**Date:** September 11, 2026  
**Venue Target:** SoICT 2026  

---

## 1. Literature Positioning & Gap Analysis

| Research Area / Key Works | What Was Already Solved | The Critical Remaining Gap | Our Proposed Contribution | Verifiable Evidence Required |
| :--- | :--- | :--- | :--- | :--- |
| **Pathology Site Confounding**<br>*(Howard et al. 2021, Komen et al. 2024, Komen et al. 2026 PathoROB)* | Proved that digital pathology foundation models encode strong acquisition-site shortcuts that leak into downstream predictions; designed curated synthetic/controlled splits. | Did not formulate a decision-theoretic framework for model selection when evaluation registries have missing site--label combinations. Assumed benchmarks can be evaluated by standard point metrics. | Formulate support deficiency as a partial identification problem for **pairwise model comparison**, deriving sharp bounds on comparative accuracy differences. | Proof of comparative bounds; empirical demonstration that naive rankings reverse under missing cells on PathoROB and TCGA. |
| **Partial Identification in Econometrics**<br>*(Manski 2003, Stoye 2009, Tetenov 2012)* | Established sharp bound envelopes for treatment effects and counterfactual outcomes under missing data and selection mechanisms. | Focused on single-variable scalar estimands or treatment choice under exogenous policy bounds; not applied to multi-model supervised classification ranking on observational benchmark registries. | Extend partial identification to **paired comparative accuracy** on shared observational units under declared target distributions $Q$. | Mathematical derivation of pairwise estimand $\Delta_Q(A,B)$, completion classes $\mathcal{C}(P)$, and paired achievable ranges. |
| **Model Selection & Benchmark Ranking**<br>*(Demsar 2006 JMLR, Benavoli et al. 2017 JMLR, Fong & Holmes 2020)* | Developed rigorous statistical hypothesis tests (Wilcoxon, Friedman, Bayesian rope) for comparing classifiers across multiple datasets under complete data. | Assumes evaluation data satisfy support positivity (all target domain strata are observable). Collapses when observational benchmarks have zero empirical support in key strata. | Introduce a **support-aware decision rule** with margin $\delta$ producing a three-way verdict ($A \succ B$, $B \succ A$, or $\text{Unresolved}$) and partial dominance DAGs. | Quantitative evaluation of False Superiority Declaration Rate (FSDR) and Selection Regret across 4 missingness regimes. |
| **Active Testing & Best-Arm Identification**<br>*(Audibert & Bubeck 2010, Jamieson et al. 2014, Kasy & Sautmann 2021)* | Developed sample-efficient sequential sampling rules to identify the top-performing arm in multi-armed bandits under known reward distributions. | Assumes arbitrary unconstrained sampling of individual reward instances; in digital pathology, acquiring tissue slides requires physical specimen retrieval and histopathological re-staining. | Formalize a **budgeted acquisition policy** focused on resolving tied or uncertain pairwise model dominances under constrained slide acquisition. | Controlled budget-vs-regret curves showing sample reduction compared to uniform/random slide acquisition. |
| **Prior CABV (v1–v5)**<br>*(Previous versions of this manuscript)* | Developed an empirical support certificate and computed wide marginal accuracy intervals $[L_m, L_m + \omega]$ for individual models. | Passive identification reporting. Wide marginal intervals often overlap trivially (e.g. $[0.33, 0.96]$), leaving the practitioner with no actionable guidance on which model to deploy. | Transform CABV from a passive auditor into an **actionable model comparison engine** that directly resolves pairwise superiority and quantifies ranking reliability. | Elimination of false superiority claims while maintaining non-trivial resolution rates on real pathology models. |

---

## 2. Distinction from Mere Incrementalism

1. **Not just renaming bounds:** Previous marginal bounds $[L_A, L_A+\omega]$ and $[L_B, L_B+\omega]$ had overlapping ranges that paralyzed decision-making. By analyzing the *joint distribution of errors on shared units*, direct pairwise bounds $[\bar{\Delta}_{\mathcal{O}} - \omega, \bar{\Delta}_{\mathcal{O}} + \omega]$ explicitly account for prediction concordance.
2. **Actionable Decision Output:** Rather than presenting an analyst with two wide, uninterpretable intervals, our method outputs a concrete decision graph:
   $$\mathcal{G} = (\mathcal{M}, \mathcal{E}), \quad (A \to B) \in \mathcal{E} \iff \text{LowerBound}(\Delta_Q(A,B)) > \delta$$
   identifying the exact non-dominated Pareto frontier $\mathcal{M}^*$ of models.
3. **Quantifiable Decision Utility:** We directly measure and optimize **Selection Regret** and **False Superiority Rate**, bridging the gap between theoretical partial identification and practical benchmark engineering.
