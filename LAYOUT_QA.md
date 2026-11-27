# Layout & Float QA Report: Step 1 Upgrade

**Manuscript Title**: *Support-Aware Model Comparison in Multi-Site Pathology Benchmarks*  
**Date**: September 22, 2026  
**Venue Format**: Springer CCIS / LNCS (`llncs.cls`), single-blind, 12-page main-content limit excluding references.

---

## 1. Compliance Checklist (YES / NO)

| Requirement / Float Item | Verified Status | Page & Placement Details |
| :--- | :---: | :--- |
| **Table 1: Prior-Art Table** | **YES** | Page 3, Section 2 (Related Work). Compact 6-column format (`Approach`, `Target specification`, `Missing-support treatment`, `Main output`, `Extra assumptions / models`, `Acquisition`), neutral scholarly tone, no checkmarks, no margin overflow, text fully readable at 100% zoom. |
| **Table 2: Simulation Grid** | **YES** | Page 7, Section 5.1. Source order: setup paragraph $\to$ *"Table 2 reports the full grid."* $\to$ Table 2 $\to$ interpretation paragraph beginning *"At $\rho \geq 0.4$..."* $\to$ Section 5.2. Renders strictly before Section 5.2. |
| **Table 3: Registry Audits** | **YES** | Page 8, Section 6.1. Source order: TCGA audit paragraph $\to$ DANTA-MIL / PathoROB paragraph $\to$ Patho-Bench paragraph $\to$ Table 3 $\to$ `\subsection{The Result Depends on Site Resolution}`. Renders strictly before Section 6.2 begins. |
| **Table 4: Target Sensitivity** | **YES** | Page 8, Section 6.2. Source order: target-definition paragraph ($Q_{\rm obs}, Q_{\rm sw}, Q_{0.5}$) $\to$ Table 4 $\to$ continuous $Q_\lambda$ paragraph $\to$ metadata stress-test paragraph. Renders within Section 6.2; zero split sentences. |
| **Table 5: TCGA Model Results** | **YES** | Page 10, Section 7.1. Source order: primary 4-model results $\to$ Brier robustness paragraph $\to$ ABMIL paragraph $\to$ site-probe paragraph $\to$ Table 5 $\to$ `\subsection{A Masked Reference with a Known Ordering}`. Renders strictly before Section 7.2 begins; does NOT drift into PathoROB section. |
| **Table 6: Masked Reference** | **YES** | Page 11, Section 7.2. The sentence *"Under uniform $Q(c)=0.1$, this complete-reference accuracy is 0.964 for Phikon and 0.911 for ResNet-50, a gap of 0.053."* is completely uninterrupted on Page 10. Table 6 appears after the masking protocol paragraph ($k \in \{1,2,3,5\}$) and before the result interpretation paragraph. |
| **Table 7 + Figure 2: Reveal** | **YES** | Page 12, Section 7.3. Source order: Section 7.3 intro $\to$ definition of $N_c, m_c(b), w_j$ $\to$ Eq. (8) $\to$ explanation of $W_b$ $\to$ Proposition 2 $\to$ Proof $\to$ mass-greedy paragraph $\to$ Table 7 $\to$ Figure 2 $\to$ result paragraph. Proposition 2 and Proof are contiguous on Page 11; zero table or figure between them. Slide weight sentence is completely uninterrupted. |
| **No Sentence Split by a Float** | **YES** | Audited across entire manuscript: zero sentences are broken across float environments. |
| **Main Content $\le 12$ Pages** | **YES** | All main content (Sections 1 through 9, plus Disclosure of Interests) finishes entirely on Page 12. |
| **References Begin on Page 13** | **YES** | References heading and Reference [1] begin cleanly at the top of Page 13 (`pytest soict_siteconfound/test_paper_pdf_compliance.py` passing 3/3). |

---

## 2. Page-by-Page Map of Compiled PDF (`soict2026_paper.pdf`)

- **Page 1**: Title, Author metadata, Abstract, Section 1 (Introduction, Paragraphs 1--5)
- **Page 2**: Figure 1 (CABV Overview diagram), Section 1 wrap-up
- **Page 3**: Section 2 (Related Work: site effects, validation, partial identification & overlap), Table 1 (compact 6-column prior-art comparison table)
- **Page 4**: Section 3 (What Can the Benchmark Support?), Section 3.1 (Target and available evidence, Eq. 1), Section 3.2 (Support-only bounds, Proposition 1, Proof, Corollary 1)
- **Page 5**: Theorem 1 (Pairwise outer envelope, Eq. 3, Proof), bounded additive functional scope, Section 3.3 (From envelopes to decisions, Eq. 4, support-certification slack $\gamma$ Eq. 5, Clopper--Pearson Eq. 6)
- **Page 6**: Section 3.3 non-dominated set, Section 4 (The CABV Audit), Section 5 (Controlled Simulations), Section 5.1 (Confounding Can Change the Reported Winner intro, Table 2 setup & interpretation)
- **Page 7**: Table 2 (Simulation Grid), Section 5.2 (Missing Support: Reliability and Decision Cost), Section 6 (Registry Audits), Section 6.1 (Patient Separation and Site--Label Support intro)
- **Page 8**: Section 6.1 Patho-Bench finding, Table 3 (Metadata certificates under uniform targets), Section 6.2 (The Result Depends on Site Resolution), Table 4 (Post-hoc target sensitivity), continuous $Q_\lambda$ sensitivity, metadata stress test
- **Page 9**: Section 7 (Model Comparisons and Additional Evidence), Section 7.1 (Four Audited Predictors on TCGA-Lung), Brier utility check, ABMIL architecture check
- **Page 10**: Site-probe analysis, Table 5 (Patient-level TCGA-Lung results), Section 7.2 (A Masked Reference with a Known Ordering), slide-equal estimand (Eq. 7), complete-reference contrast ($0.053$), masking protocol
- **Page 11**: Table 6 (Masked fixed-reference comparisons), masking result interpretation, Section 7.3 (From Additional Evidence to a Certified Decision), reveal width $W_b$ (Eq. 8), Proposition 2 (Width-optimal reveal order), Proof of Proposition 2
- **Page 12**: Mass-greedy policy definition, Table 7 (Ten-slide replay under fixed $Q$), Figure 2 (Certified fraction vs slides revealed), replay result interpretation, Section 8 (Discussion and Limitations), Section 9 (Conclusion), Disclosure of Interests
- **Page 13**: References [1]--[15]
- **Page 14**: References [16]--[29]
- **Page 15**: References [30]--[31]

---

## 3. Scientific Freeze Confirmation

- **CABV Equations**: Exact preservation of Eq. (1) target estimand, Eq. (2) single-model bound, Eq. (3) pairwise outer envelope, Eq. (4) plug-in envelope, Eq. (5) certification slack $\gamma$, Eq. (6) Clopper--Pearson envelope, Eq. (7) slide-equal accuracy, Eq. (8) reveal width $W_b$.
- **Theorem Statements & Proofs**: Proposition 1, Corollary 1, Theorem 1, Proposition 2 all identical.
- **Experimental & Numerical Values**: Zero values modified across all tables (Simulation grid Table 2, Certificates Table 3, Target sensitivity Table 4, TCGA results Table 5, Masking replay Table 6, Slide reveal Table 7).
- **Figures 1 and 2**: Vector graphics files (`figures/fig_final_overview.pdf`, `figures/fig_final_acquisition.pdf`) unchanged in content.
- **Bibliography & Citations**: Identities and keys preserved; compiled cleanly with standard Springer LNCS alphabetical ordering (`splncs04.bst`).
