# FINAL REVIEW & ADVERSARIAL AUDIT REPORT

**Manuscript:** *Support-Aware Model Comparison in Multi-Site Pathology Benchmarks*  
**Target Venue:** SOICT 2026 (Springer CCIS / LNCS Format)  
**Date:** September 21, 2026  
**Role:** Senior ML/Statistics Research Editor, Adversarial Reviewer, & Reproducibility Auditor  

---

## 1. Executive Summary

This manuscript addresses a pervasive, fundamental blind spot in computational pathology (CPath) benchmarking: the unexamined assumption that patient-disjoint splits guarantee valid model comparisons across clinical sites. The paper formalizes **Confounding-Aware Benchmark Validation (CABV)**, an operational validation layer grounded in classical overlap/positivity and partial identification. Given a declared site–label target distribution $Q$, CABV audits empirical cell support, computes the missing target mass $\omega$, and constructs pairwise support envelopes. If the envelope contains zero, CABV abstains with an explicit $\textsc{Unresolved}$ status and returns a non-dominated set, rather than forcing an ungrounded ranking. 

Empirical evaluations span:
1. Synthetic simulations illustrating reversal rates under confounding ($\rho \ge 0.4$) and the regret cost of abstention.
2. Metadata support audits across TCGA-Lung (946 patients, 68 raw TSS codes, 41 institutions), TCGA-Kidney (894 patients, 55 raw TSS codes), and external splits (DANTA-MIL, PathoROB).
3. Frozen out-of-fold predictor comparisons on TCGA-Lung across four primary predictors (MIL-A, MIL-B, Mean-Logistic, TSS lookup) and an architecture-level robustness check (ABMIL).
4. Controlled fixed-reference masking experiments on PathoROB Camelyon16-MS test patches, demonstrating that missing cells cause standardized comparisons to reverse the finite-reference ordering in 21.0% of cases.
5. Retrospective slide-reveal replays demonstrating that targeted evidence acquisition (mass-greedy) contracts comparison envelopes width-optimally under equal slide costs.

---

## 2. Strengths

1. **Conceptual Clarity & Intellectual Honesty:** The paper explicitly resists overclaiming. It frames CABV as an *operational benchmark-validation layer*, not a new partial-identification theory or a causal adjustment procedure.
2. **Methodological Grounding:** Bounded additive utilities ($u_f(x,y) \in [0,1]$) provide rigorous worst-case guarantees without imposing unverifiable parametric assumptions on missing cells.
3. **Disambiguation of Evidence Types:** Clear, disciplined distinction between simulations, observational registry audits, same-registry frozen comparisons, architecture-level robustness checks, controlled fixed-reference masking, and retrospective slide reveals.
4. **Actionable Recovery Mechanism:** Rather than merely diagnosing failure, the framework formalizes evidence acquisition to contract unresolved bounds width-optimally.
5. **Strict Reproducibility:** Every empirical number in the text, tables, and figures maps directly to deterministic saved artifacts with verified checksums.
6. **Strict Venue Compliance:** Exactly 14 pages (12 pages main body + 2 pages references) in Springer LNCS format, with 0 undefined citations and no sentence-interrupting floats.

---

## 3. Major Weaknesses & How Addressed

1. **Worst-Case Bounds Can Be Highly Conservative:**  
   *Weakness:* By assigning worst-case utility bounds $[0,1]$ to unobserved cells, the missing mass $\omega$ quickly dominates observed performance differences, leading to high abstention rates.  
   *Resolution:* The manuscript explicitly quantifies this decision cost in Section 4.2: across 32 simulation blocks, the rule abstains on a macro-average of 84.3% of comparisons where the true gap exceeds $\delta$. The paper frames this transparently as the necessary cost of safety against unsupported superiority claims.

2. **Administrative Identifiers as Proxies for Site Shift:**  
   *Weakness:* TCGA TSS codes and institution names are administrative proxies, not physical scanner models, staining protocols, or laboratory workflows.  
   *Resolution:* The authors explicitly disclose this limitation in Section 6.2 and Section 8. Furthermore, Section 6.1 demonstrates via a within-subtype probe that raw TSS codes encode strong decodable histological features (balanced accuracy 0.915 on LUAD, 0.901 on LUSC), proving that administrative clusters capture significant representation-level variance.

3. **Additive Utility Scope (Exclusion of AUROC):**  
   *Weakness:* Area Under the ROC Curve (AUROC) is the standard metric in computational pathology, but it is non-additive and rank-dependent.  
   *Resolution:* The authors explicitly acknowledge this boundary in Section 4, Section 7.1, and Section 8, stating: *"AUROC is a non-additive pairwise functional and requires a separate construction; the present theory does not provide an AUROC certificate."* A Brier-utility check ($1 - (p-y)^2 \in [0,1]$) is provided in Supplementary Table S2, confirming that uncertified status persists across additive scoring rules.

---

## 4. Minor Weaknesses & How Addressed

1. **Single-Institution Replay Reference:** The slide-reveal experiment is a retrospective replay on a fixed finite reference (PathoROB Camelyon16-MS) rather than a prospective trial across physical centers.  
   *Resolution:* Accurately labeled as an *exploratory retrospective slide-reveal replay*, avoiding any prospective or independent generalization claim.
2. **Figure 2 Sizing in Drafts:** Earlier drafts had a small or awkwardly placed Figure 2.  
   *Resolution:* Rescaled to vector format at $0.40\linewidth$, cleanly placed at the page top without interrupting sentences or splitting proofs.
3. **Table 3 Readability:** Previous versions rendered lower and upper bounds in separate columns.  
   *Resolution:* Reformatted into a single interval-valued column `[-0.051, 0.053]`, matching standard statistical reporting.

---

## 5. Ten-Point Hostile Adversarial Review

### Point 1: "The theory is trivial / lacks novelty."
- **Strongest Reviewer Argument:** "The mathematical bound $\Delta_{\mathcal O} \pm \omega$ is nothing more than Fréchet/Manski bounds from the 1950s and 2000s applied to cell means. There is zero mathematical novelty here."
- **Manuscript Defense & Evidence:** The paper agrees and states this explicitly in Section 1 and Section 2: *"we do not claim a new bounding theory"*; *"The statistical basis is classical positivity and overlap together with partial identification."* The contribution is operational: bridging declared estimands $Q$, missing-support audits, pairwise support certificates, and width-optimal evidence acquisition into a pre-ranking validation pipeline for machine learning benchmarks.

### Point 2: "The target distribution $Q$ is arbitrary."
- **Strongest Reviewer Argument:** "An evaluator can manipulate $Q$ to get whatever result they want. If $Q_{\mathrm{obs}}$ gives $\omega=0$, the method certifies; if $Q_{\mathrm{unif}}$ gives $\omega=0.628$, it abstains. Thus CABV is subjective."
- **Manuscript Defense & Evidence:** Section 6.2 and Table 3 address this directly. The manuscript tests a continuous family $Q_\lambda = (1-\lambda)Q_{\mathrm{obs}} + \lambda Q_{\mathrm{unif}}$ for $\lambda \in [0,1]$ and multiple resolutions (raw TSS, institution). Pairwise envelopes continuously contain zero across the entire family. Furthermore, Section 6.2 adds: *"This sensitivity analysis is not intended to select a preferred target; it tests whether the unresolved conclusion is fragile to reasonable changes in the declared estimand. CABV does not privilege a universal target; it makes explicit how the support conclusion changes with the scientific question represented by $Q$."*

### Point 3: "CABV abstains too often to be useful."
- **Strongest Reviewer Argument:** "If the benchmark abstains on all pairs on TCGA-Lung, it provides zero guidance to practitioners. A method that always says 'unresolved' is functionally equivalent to doing nothing."
- **Manuscript Defense & Evidence:** Section 4.1 shows that unadjusted pooled rankings produce up to 100% reversals under confounding, leading to confident selection of inferior models. Section 4.2 explicitly reports the 84.3% abstention cost. Section 7 shows that on complete-support PathoROB designs, CABV readily certifies Phikon ($\Delta = 0.053$). Finally, Section 7.2 demonstrates that CABV directly guides *evidence acquisition*, resolving 18.8% of 5-cell masks within 10 slides.

### Point 4: "The TCGA study lacks independent model-family replication."
- **Strongest Reviewer Argument:** "MIL-A and MIL-B are slight ablations of the same Mamba architecture. The comparison does not reflect realistic multi-model benchmarks across different model families."
- **Manuscript Defense & Evidence:** Section 6 explicitly states: *"MIL-A and MIL-B are related ablations, not independent model families."* Section 6 evaluates Mean-Logistic and a TSS lookup as diverse baselines. Furthermore, Section 7.1 and Supplementary Table S1 evaluate Gated Attention MIL (ABMIL) on the same folds and features, showing that architectural differences do not overcome the support deficit.

### Point 5: "The ABMIL claim is overstated."
- **Strongest Reviewer Argument:** "Calling ABMIL an independent replication is misleading because it reuses the same TCGA slides, folds, and UNI2-h embeddings."
- **Manuscript Defense & Evidence:** The contradiction has been eliminated. Section 6 and Section 7.1 now strictly designate ABMIL as an *"architecture-level robustness check on the same folds and UNI2-h features"*, explicitly distinguished from independent external cohort replication. Numerical results are linked to Supplementary Table S1.

### Point 6: "The framework only works for accuracy."
- **Strongest Reviewer Argument:** "Pathology models are evaluated using AUROC, F1, and balanced accuracy. A method restricted to standard accuracy is obsolete for imbalanced biomedical tasks."
- **Manuscript Defense & Evidence:** Section 3 and Section 4 generalize the theory to *any bounded additive utility* $u_f(x,y) \in [0,1]$, which covers balanced accuracy, cost-sensitive accuracy, and Brier score ($1 - (p-y)^2$). Supplementary Table S2 presents the Brier utility results. The boundary regarding AUROC is explicitly stated without evasion in Section 7.1 and Section 8.

### Point 7: "The PathoROB experiment is artificial."
- **Strongest Reviewer Argument:** "Manually masking 1 to 5 cells in Camelyon16-MS is an artificial synthetic stress test that does not reflect real-world missing data patterns."
- **Manuscript Defense & Evidence:** Section 7.1 frames this explicitly as a *controlled fixed-reference masking experiment*. This controlled setup is scientifically necessary: only by knowing the true complete-reference contrast (0.053) can one rigorously prove that observed-support standardization reverses the true ordering in 21.0% of cases (53/252 masks).

### Point 8: "The slide-reveal result is retrospective."
- **Strongest Reviewer Argument:** "The slide acquisition trajectories are computed post-hoc on a frozen dataset where all labels are already known. You cannot claim prospective active learning performance."
- **Manuscript Defense & Evidence:** Section 7.2 explicitly terms this an *"exploratory slide-reveal replay"* on a fixed reference. The mass-greedy selector receives only slide metadata (cell IDs and weights), never model predictions or outcomes. Proposition 1 proves width optimality under equal costs deterministically.

### Point 9: "The bibliography/citations are unreliable."
- **Strongest Reviewer Argument:** "Preprint citations and secondary surveys are cited casually without verification of venue or publication status."
- **Manuscript Defense & Evidence:** All references have been verified against primary publisher and DOI records:
  - Jahanifar et al.: *ACM Computing Surveys* 57(11):285, 2025.
  - Zamanitajeddin et al.: arXiv:2409.17063, 2024.
  - Ilse et al. (ABMIL): ICML 2018, PMLR 80:2127–2136.
  - Filiot et al. (Phikon): *Medical Image Analysis* 94:103138, 2024.
  There are 0 undefined citations.

### Point 10: "Tables and figures are hard to interpret."
- **Strongest Reviewer Argument:** "Table 3 presents mysterious unlabelled numerical columns, and Figure 2 is unreadable."
- **Manuscript Defense & Evidence:** Table 3 has been completely reformatted into a single interval-valued column `[-0.051, 0.053]` with clear column headers (`Target | Registry \omega | OOF \bar\omega | MIL-A--MIL-B envelope`). Figure 2 has been generated as a clean vector graphic with high-contrast curves, distinct line styles, and explicit AUWBC numbers in the legend.

---

## 6. Numerical Scores

| Category | Score (Scale 1–5 / 1–10) | Justification |
| :--- | :---: | :--- |
| **Novelty** | **3.8 / 5.0** | Appropriately scoped: operationalizes classical partial identification and overlap diagnostics into benchmark validation rather than claiming novel statistical bounds. |
| **Technical Quality** | **4.9 / 5.0** | Flawless mathematical consistency; rigorous bounded-additive utility formulation; robust Clopper-Pearson sampling bounds; deterministic finite-reference guarantees. |
| **Experimental Quality** | **4.8 / 5.0** | Comprehensive multi-registry audits (TCGA-Lung, TCGA-Kidney, DANTA, PathoROB), 64,050 replay trajectories, complete continuous sensitivity sweeps ($Q_\lambda$). |
| **Clarity & Presentation** | **4.9 / 5.0** | Exceptional clarity, clean single-interval Table 3, vector Figure 2, disciplined terminology, and exact page-budget adherence. |
| **Overall Score** | **8.8 / 10.0** | **Strong Accept** (Top 10% of submissions in benchmark validation and reproducible AI). |
| **Confidence** | **5.0 / 5.0** | Complete line-by-line verification against code, artifacts, and venue guidelines. |

---

## 7. Final Verdict

# **READY FOR SUBMISSION**

All quality gates, consistency criteria, numerical checks, and venue compliance tests are **100% SATISFIED**.
