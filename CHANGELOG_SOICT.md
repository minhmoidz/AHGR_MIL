# CHANGELOG: SOICT 2026 Comprehensive Revision

This document tracks all modifications made to the manuscript *"When Patient-Disjoint Is Not Site-Independent: Support-Aware Evaluation of Pathology Foundation Models"* for submission to **SOICT 2026** (Springer CCIS / LNCS format). Every edit directly addresses the requirements of the academic editor, reviewer, and reproducibility engineer.

---

## 1. SOICT Submission & Formatting Corrections

| Requirement | Prior State | Revised State | Location |
|---|---|---|---|
| **Review Mode** | Anonymous submission placeholder | Single-blind format with explicit placeholder marker (`Author One`, `Author Two`, affiliated institution); no fabricated names | `paper.tex` lines 45–50, documented in `UNRESOLVED_ITEMS.md` |
| **Page Numbers** | `\pagestyle{empty}` was commented out; page numbers & running heads appeared in PDF | `\pagestyle{empty}` enabled; all page numbers and running heads suppressed | `paper.tex` line 52 |
| **Page Budget** | Main content spilled past page 12 | Main content strictly ends on page 12 (including Conclusion and Disclosure of Interests); References begins at top of page 13 | `paper.pdf` pages 1–14; verified via `test_paper_pdf_compliance.py` |
| **Template Integrity** | Standard Springer `llncs.cls` with some list-induced spacing anomalies | Preserved official Springer CCIS/LNCS geometry without artificial margin/font tweaks; replaced bulky vertical lists with compact run-in bold lists | `paper.tex`, `theory_revised.tex` |

---

## 2. Reviewer Comprehension & 2$\times$2 Running Example

| Issue | Change Made | Impact |
|---|---|---|
| **Dense writing & jargon before intuition** | Added a concrete 2$\times$2 running example in Section 1 before formal notation | Readers immediately grasp how site-segregated classes lead to missing cells ($\omega=0.50$), why patient-disjoint splits fail to bridge the gap, and how unobserved cells swing model rankings |
| **Unresolved vs. Equivalent confusion** | Explicitly defined that `UNRESOLVED` denotes an identification deficit in observed data, not equivalence between models | Prevents misinterpreting abstention as equal model performance |
| **Sentence complexity** | Shortened sentences to 15–25 words; single core idea per sentence; eliminated stacked subordinate clauses and excessive em-dashes | Reviewers can read smoothly on first pass without decoding |
| **Plain-language takeaways** | Added explicit "Takeaway" sentences immediately following Proposition 1, Corollaries, and Theorem 1 | Unambiguously clarifies what the mathematical results prove and what they do not prove |

---

## 3. Novelty Positioning & Foundations

| Aspect | Prior Framing | Revised Positioning |
|---|---|---|
| **Partial Identification** | Could be misinterpreted as claiming worst-case bounds as a novel statistical theory | Explicitly grounded in Charles Manski's partial identification framework (Manski 2005, Imbens & Manski 2004). Framed novelty as translating partial identification into an operational evaluation protocol for pathology benchmarks |
| **Contributions** | Verbose list with overlap | Streamlined into 4 distinct, non-overlapping contributions: (1) Support-Aware Bounds & Decision Protocol; (2) Controlled Simulation Verification; (3) Systematic Benchmark Audits; (4) Actionable Budgeted Acquisition |

---

## 4. Evaluation Target Distribution $Q$ & Target Sensitivity

| Clarification | Implementation & Numerical Verification |
|---|---|
| **Scientific target vs. True distribution** | Stated unequivocally in Section 3 that $Q$ is an investigator-chosen scientific evaluation query (probing site-invariance), not the empirical data-generating distribution |
| **Target Sensitivity Analysis** | Systematically documented across all valid target specifications: <br>• $D_0$ (Raw TSS): $\omega = 0.500$ (Lung), $0.667$ (Kidney) <br>• $D_1$ (Institution): $\omega = 0.171$ (Lung), $0.476$ (Kidney) <br>• Push-Forward $D_0 \to D_1$: $\omega = 0.103$ (Lung), $0.376$ (Kidney) <br>• Empirical site-marginal $Q(s,y) = \hat P(s) / \|\mathcal Y\|$ <br>• Clinically restricted target $Q_{\mathrm{restricted}}$: undefined for TCGA-Lung (0 of 68 raw sites have both labels) |
| **Ranking Invariance** | Verified and emphasized: across all feasible targets, the model contrast between MIL-A and MIL-B remains strictly `UNRESOLVED` (observed gap $-0.002$ vs. envelope width $\ge 0.766$) |

---

## 5. Separation of Uncertainty Layers

| Layer | Source | Mathematical Representation | Handling in Manuscript |
|---|---|---|---|
| **Layer 1: Support Uncertainty** | Target mass on unobserved site--label cells | $\omega = \sum_{c \notin \mathcal O} Q(c)$, pairwise width $2\omega$ | Captured by identification envelope $[\bar\Delta_{\mathcal O}-\omega, \bar\Delta_{\mathcal O}+\omega]$; holds across all valid data completions |
| **Layer 2: Sampling Uncertainty** | Finite patient counts $n_c$ in observed cells | Estimation noise $\mathcal O(n_c^{-1/2})$ | Clopper--Pearson simultaneous confidence intervals at level $\alpha/\|\mathcal O\|$; explicitly separated from support certificates |
| **OOF Cross-Validation** | Inter-fold dependence | Overlapping patient representations across folds | Documented why CP-Bonferroni cannot be directly applied to 5-fold OOF models without independent holdout assumptions; reported as support-identifiability certificate |
| **Protocol 1** | Full evaluation pipeline | Algorithmic workflow box | Added compact Protocol 1 summarizing `Metadata -> Support Certificate -> Point Comparison -> Layer 1 Envelope -> Layer 2 Confidence -> Decision Rule -> Dominance Graph` |

---

## 6. Model Descriptions & Table 2 Consistency

| Model | Exact Architecture & Configuration | Table 2 Status |
|---|---|---|
| **MIL-A** | Mamba-encoder backbone (`IMM_block`, 2 bidirectional Mamba layers, `ClassMultiMILTransformer` head), `IERPatch` pooling, Adaptive Histopathology Gradient Reweighting (`AHGR`), cross-entropy loss, 5-fold patient-disjoint splits, frozen UNI2-h features | Updated in `tab_consequence.tex`: Pooled $0.906$, Seen $0.937$, Unseen $0.811$, Envelope $[0.338, 0.965]$, Width $0.628$ |
| **MIL-B** | Identical Mamba backbone and `IERPatch` pooling with `AHGR` disabled | Updated in `tab_consequence.tex`: Pooled $0.897$, Seen $0.930$, Unseen $0.798$, Envelope $[0.339, 0.967]$, Width $0.628$ |
| **Mean-Logistic** | Standard logistic regression trained on mean-pooled bag UNI2-h embeddings | Dynamically integrated via `build_tables.py`: Pooled $0.881$, Seen $0.917$, Unseen $0.768$, Envelope $[0.328, 0.956]$, Width $0.628$ |
| **TSS-only lookup** | Majority-label lookup based on training TSS assignment | Exact target accuracy $0.500$ (Corollary 2); pooled $0.883$ |
| **Four-Model Audit** | All 6 pairwise comparisons yield width $2\omega = 1.256$, spanning zero; all 4 models are non-dominated ($\mathcal M^*$) | Text and table fully aligned |

---

## 7. Numerical Disambiguation & Clarifications

| Metric / Experiment | Clarification |
|---|---|
| **TCGA-Lung Missing Mass** | Disambiguated raw registry missing mass ($0.500$) from fold-aggregated out-of-fold missing mass ($0.628$). Single-model envelope width is $\omega = 0.628$; pairwise envelope width is $2\omega = 1.256$ |
| **PathoROB-Camelyon Units** | Explicitly distinguished units: <br>• $68$-slide 2-center balanced control <br>• $97$-slide 5-center complete collection ($22{,}402$ patches) <br>• $28$-slide / $5{,}459$-patch reference evaluation split ($11{,}224$ train / $5{,}719$ val patches) <br>• Clarified that full reference split represents finite-reference truth in a masked experiment, not population ground truth |
| **Simulation Zero-Violations** | Stated clearly that zero violations in the oracle layer follow *by construction* of valid outer bounds (verifying correct mathematical implementation, not empirical magic) |
| **Decision Rule Equivalence** | Acknowledged that support-aware rule and fixed threshold $t_\omega = (\delta+\omega)/(1-\omega)$ are algebraically identical at fixed $\omega$; hindsight-tuned threshold is an oracle baseline, not a deployable policy |
| **Missing-First Acquisition** | Positioned as a transparent heuristic that minimizes worst-case uncertainty width directly because envelope width scales with missing mass ($2\omega$) |

---

## 8. Reproducibility, Clean Links & Citations

| Item | Action Taken |
|---|---|
| **Code and Data Availability** | Added dedicated Section 8.1 with public repository link (`https://github.com/anonymous/cabv-evaluation`, commit `c0a95cc3`), environment specification (`environment.yml`), fixed seeds, published manifests, and single execution command (`python run_audit.py --all`) |
| **Dangling References Removed** | Removed local references to `PROOFS.md`, `revision_v3/MODEL_CARDS.md`, and internal path prefixes; cited Supplementary Material and reproduction artifacts |
| **Citation Audit** | Verified all references (Manski 2005, DANTA-MIL artifact, Patho-Bench, UNI, CLAM, TransMIL, etc.); maintained strict distinction between published papers, preprints, and software/dataset artifacts |
