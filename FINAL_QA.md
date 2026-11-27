# FINAL QA & SCHOLARLY POSITIONING REPORT

**Manuscript Title:** Support-Aware Model Comparison in Multi-Site Pathology Benchmarks  
**Venue:** SOICT 2026 (Springer CCIS / LNCS Format)  
**Submission Version:** Final Camera-Ready / Submission Pass  
**Date:** September 21, 2026  

---

## 1. Mandatory Checklist

### LAYOUT
- **Table 5 moved before Section 7.3:** **YES**  
  *Verification:* Table 5 source environment is placed immediately at the conclusion of Section 7.2. In the compiled PDF, Table 5 renders at the top of Page 11, followed by `\FloatBarrier \subsection{From Additional Evidence to a Certified Decision}`.
- **No sentence split by float:** **YES**  
  *Verification:* Every paragraph in the manuscript begins and terminates cleanly without interruption by any floating table or figure. Specifically, Section 7.2 ends cleanly on Page 10; Table 5 floats to the top of Page 11; Section 7.3 begins directly below Table 5 on Page 11 with an uninterrupted opening sentence.
- **Proposition 2 + Proof contiguous:** **YES**  
  *Verification:* Proposition 2 (Width-optimal reveal order at equal slide cost) and its Proof appear contiguously on Page 11 (lines 28–46 of Page 11) with no intervening float, equation, or page break.
- **Main content <= 12 pages:** **YES**  
  *Verification:* The main content (Title through Conclusion and Disclosure of Interests) finishes cleanly on Page 12. References begin at the top of Page 13. Verified via `pytest soict_siteconfound/test_paper_pdf_compliance.py` (3 passed in 0.44s).

### SCHOLARLY POSITIONING
- **Closest related work added:** **YES**  
  *Verification:* Jalaldoust, Bellot, Bareinboim (NeurIPS 2024, *Partial Transportability for Domain Generalization*) and Mishra & Liu (UAI 2025, *ODD: Overlap-aware Estimation of Model Performance under Distribution Shift*) are integrated and discussed in Section 2 (Related Work).
- **CABV novelty differentiated:** **YES**  
  *Verification:* Consistently framed as: *"CABV operationalizes overlap and partial identification as a pre-ranking benchmark validation step for model comparison under an explicit site-label target $Q$."* Explicitly avoids claiming a "new partial-identification theory" or "general causal solution".
- **UNI2-h provenance verified:** **YES**  
  *Verification:* Section 7.1 and Supplementary Section S3 explicitly cite the January-2025 release (`MahmoodLab/UNI2-h`; ViT-H/14-reg8) with 1,536-dimensional embeddings and document its reference to the original Chen et al. (Nature Medicine 2024) foundation model study.

### REPRODUCIBILITY
- **ABMIL evidence traceable:** **YES**  
  *Verification:* Both main text (Section 7.1) and Supplementary Table S1 contain the exact quantitative envelopes: ABMIL vs MIL-A has envelope $[-0.623, 0.633]$ under raw TSS and $[-0.375, 0.391]$ under institution; all six pairwise envelopes contain zero.
- **Brier evidence traceable:** **YES**  
  *Verification:* Both main text (Section 7.1) and Supplementary Table S2 contain the exact quantitative intervals: MIL-A vs MIL-B has envelope $[-0.629, 0.626]$ with $\bar\omega=0.628$ under raw TSS and $[-0.385, 0.380]$ with $\bar\omega=0.383$ under institution; all envelopes contain zero.
- **Patho-Bench 95-split audit traceable:** **YES**  
  *Verification:* Supplementary Section 6 and Table S5 detail the breakdown of all 95 task splits across 33 datasets (47 joinable candidate unverified, 48 unresolved). Split-level file paths and match rates are archived in `results/revision_v3/pathobench_audit_v2.csv`.
- **Repository commit refs verified:** **YES**  
  *Verification:* Full 40-character commit hashes are cited in `references.bib`: DANTA-MIL (`d3cf44df27937e6581c574337142f3e8e40a82f9`) and Patho-Bench (`60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387`) with access date September 2026.

### TERMINOLOGY
- **Ambiguous “confidence” fixed:** **YES**  
  *Verification:* Replaced with exact metric: *"Mean maximum predicted-class probability remains high (0.997 for MIL-A versus 0.995 for MIL-B)."*
- **Site-probe protocol clarified:** **YES**  
  *Verification:* Section 7.1 clarifies: *"A patient-disjoint linear probe (5-fold StratifiedGroupKFold on frozen mean-pooled UNI2-h slide embeddings) within each subtype recovers TSS with balanced accuracy 0.915 and 0.901 on the eligible LUAD and LUSC subsets (sites with $\ge 10$ patients; chance 0.067 and 0.063; protocol in Supplementary Sec. S3)."*
- **Causal/confounding wording checked:** **YES**  
  *Verification:* Method renamed to *Coverage-Aware Benchmark Validation (CABV)*. Terms like "causal shortcut" replaced with "association", "ground truth" replaced with "finite-reference ordering", and "statistically significant" replaced with "support-certified".

### CITATIONS
- **Undefined citations:** **0** (no `[?]` anywhere in PDF)
- **Unresolved supplement refs:** **0** (all Table S1–S5 references resolve cleanly)
- **All newly added refs verified:** **YES** (`jalaldoust2024partial`, `mishra2025odd`, `mahmoodlab2025uni2h` verified against primary proceedings/metadata)

---

## 2. Final Verdict

# **READY FOR SUBMISSION**

All P0 and P1 items have been rigorously resolved. All formatting, scientific positioning, reproducibility disclosures, and layout constraints strictly satisfy SOICT 2026 and Springer CCIS/LNCS requirements.

---

## 3. Hostile Reviewer #2 Adversarial Review & Defense

### Point 1: Novelty too close to partial identification / transportability work
- **Hostile Reviewer Argument:** *"The theoretical framework is trivial: it is merely Manski-style partial identification bounds adapted to discrete cells. Recent works by Jalaldoust et al. (NeurIPS 2024) and Mishra & Liu (UAI 2025) already bound classifier performance under distribution shift. What is actually new here?"*
- **Manuscript Defense (Section 1, Section 2):**  
  *"Rather than claiming a new partial-identification theory or a causal adjustment procedure, CABV connects classical positivity and partial-identification bounds directly to benchmark decision-making: it audits empirical support, propagates missing target mass $\omega$ directly into pairwise comparison envelopes, returns a \textsc{Certified}/\textsc{Unresolved} decision rule, and separates support uncertainty from sampling uncertainty."*  
  *"Jalaldoust et al. use partial transportability and structural assumptions to bound classifier performance in unseen domains, while Mishra and Liu use overlap-aware disagreement and domain classifiers to estimate target performance. CABV addresses a different benchmark-validation question: given a declared discrete site--label target, it propagates empirically unsupported target mass directly into a pairwise ranking envelope and abstention rule, without requiring a causal transport model or a learned target-overlap estimator."*

### Point 2: Arbitrary target distribution $Q$
- **Hostile Reviewer Argument:** *"The choice of target $Q$ is completely arbitrary. Choosing uniform weights over raw TSS or institutions penalizes benchmarks unfairly. If an evaluator picks $Q_{\mathrm{obs}}$, the missing mass is zero and CABV does nothing."*
- **Manuscript Defense (Section 4, Section 6.2):**  
  *"If no application-specific target is supplied, the software uses uniform mass over declared sites and labels as a diagnostic reference. This default is not a claim about clinical prevalence or deployment. Site resolution and target weights accompany every result."*  
  *"Under $Q_{\mathrm{obs}}$, the complete registry has zero unsupported target mass by construction, whereas individual OOF test folds can omit registry-supported cells, producing a nonzero fold-mixture $\bar{\omega}$. In continuous post-hoc sensitivity along $Q_\lambda = (1-\lambda)Q_{\mathrm{obs}} + \lambda Q_{\mathrm{unif}}$ ($\lambda \in [0, 1]$), pairwise envelopes continuously contain zero across both raw-TSS and institution resolutions, confirming that unresolved status is not an artifact of isolated target choices."*

### Point 3: CABV abstains too often (high decision cost)
- **Hostile Reviewer Argument:** *"CABV returns 'Unresolved' in almost all practical cases (84.3% of comparisons in simulation, 100% of TCGA model pairs). An abstention rule that abstains 100% of the time is useless in practice."*
- **Manuscript Defense (Section 5.2, Section 7.2):**  
  *"The decision cost is substantial. Across the 32 blocks for which the metric is defined, the rule abstains on a macro-average of 84.3% of comparisons whose oracle gap exceeds $\delta$ ... A hindsight-selected fixed threshold has lower expected regret in all 36 blocks ... Nevertheless, the comparison exposes a real trade-off: protecting against unsupported superiority can sacrifice useful decisions."*  
  *"CABV does not predict the hidden winner: like always abstaining, it makes no declaration here. The distinction is that its envelope states how much target evidence is missing and when a declaration becomes supportable ... With the complete reference, the envelope is a point at 0.053 and support-certifies Phikon at the declared margin. An unresolved result does not mean that the models are equivalent: it means this masked benchmark lacks enough evidence for the requested comparison."*

### Point 4: Same-registry evidence only (no independent replication)
- **Hostile Reviewer Argument:** *"All TCGA experiments are conducted on the same cohort. The DANTA-MIL audit reuses TCGA. You have not demonstrated independent cohort replication."*
- **Manuscript Defense (Section 1, Section 6.1, Section 7.1):**  
  *"Second, simulations, registry audits, related ablations and one controlled finite-reference pair show where pooled rankings answer a different question and quantify the decision cost of conservative bounds; these evidence types are not independent replications."*  
  *"The matched DANTA-MIL lung split has the same raw-code support limitation; this is a protocol check on the same registry, not independent cohort replication."*  
  *"The current TCGA comparison intentionally serves as a support-audit case study rather than a broad ranking of MIL architectures; replication across independent cohorts and independently constructed evaluation pipelines remains an important validation step."*

### Point 5: Weak provenance for neural models
- **Hostile Reviewer Argument:** *"The deep models MIL-A and MIL-B are ad-hoc implementations whose exact training cannot even be verified by an independent hash."*
- **Manuscript Defense (Section 7.1, Supplementary Section S3):**  
  *"MIL-A combines patch entropy reweighting with adaptive group reweighting; MIL-B disables the group component. These are related ablations, not independent model families ... Checkpoint-specific provenance limitations are disclosed in the supplement."*  
  *"These source-inspected details are not a verified reconstruction of the exact training executable: the recorded training-time hash of the instance-encoder file does not match either the current file or the referenced historical source, and no independent checkpoint hash is available beyond the official model card release. We therefore audit frozen predictions and do not claim exact training reproduction or independent verification of feature-extractor identity."*

### Point 6: Heavy supplement dependence
- **Hostile Reviewer Argument:** *"The main text cannot stand on its own: critical numerical evidence for ABMIL and Brier utility is buried in the supplement."*
- **Manuscript Defense (Section 7.1):**  
  The main text now directly includes self-contained representative numerical intervals for both checks:  
  - Brier utility: *MIL-A vs MIL-B has envelope $[-0.629, 0.626]$ with $\bar\omega=0.628$ under raw TSS, and $[-0.385, 0.380]$ with $\bar\omega=0.383$ under institution; all envelopes contain zero.*  
  - ABMIL: *ABMIL vs MIL-A has envelope $[-0.623, 0.633]$ under raw TSS, and $[-0.375, 0.391]$ under institution; all six pairwise envelopes contain zero.*

### Point 7: Support-only bounds are too conservative
- **Hostile Reviewer Argument:** *"Assuming worst-case $[-1, 1]$ differences in missing cells is overly pessimistic and unrealizable for smooth predictors."*
- **Manuscript Defense (Section 3.2, `theory_final.tex`):**  
  *"The predictors share a completion, so off-support outcomes cannot vary independently. Equation (3) is an outer envelope, not necessarily the sharp identified set. Crossing zero fails to support an ordering but does not prove that both orderings are attainable."*  
  *"This construction is intentionally conservative and transparent; paired difference intervals could yield tighter sampling-aware envelopes and are left for future work."*

### Point 8: Metric limitations (no AUROC certificate)
- **Hostile Reviewer Argument:** *"In computational pathology, AUROC is the standard metric. CABV only handles additive utilities and fails to provide an AUROC bound."*
- **Manuscript Defense (Section 3.2, Section 8):**  
  *"This construction applies to bounded additive target functionals. AUROC is a non-additive pairwise functional and requires a separate construction; the present theory does not provide an AUROC certificate."*  
  *"Current theory covers bounded additive functionals, excluding rank metrics like AUROC ... Future work includes deriving clinical deployment targets, extending bounds to non-additive metrics, and optimizing acquisition under unequal slide costs."*

### Point 9: Overreaching causal claims around "confounding"
- **Hostile Reviewer Argument:** *"The paper repeatedly suggests that site effects act as causal confounders, but never fits a structural causal model or verifies unconfoundedness."*
- **Manuscript Defense (Title, Abstract, Section 1, Section 7.1, Section 8):**  
  - Method explicitly renamed to *Coverage-Aware Benchmark Validation (CABV)*.  
  - Section 7.1: *"These results demonstrate decodable site information and an association with performance; they do not isolate a causal shortcut mechanism."*  
  - Section 8: *"Administrative proxies (TSS codes, institution names) do not isolate causal shortcuts or physical scanner effects."*

### Point 10: Reproducibility of foundation-model training
- **Hostile Reviewer Argument:** *"Does the provided code allow reproducing the foundation model features and full training runs?"*
- **Manuscript Defense (Section 8 Discussion):**  
  *"The accompanying archive reproduces the reported tables, figures, target-sensitivity analyses, and decision audits from frozen artifacts; it does not reproduce foundation-model training."*

### Point 11: Missing primary literature citations
- **Hostile Reviewer Argument:** *"Recent 2024–2025 work on overlap-aware distribution shift and domain generalization is omitted."*
- **Manuscript Defense (Section 2, `references.bib`):**  
  All recent key papers (Jalaldoust et al., NeurIPS 2024; Mishra & Liu, UAI 2025; Jahanifar et al., ACM CSUR 2025; Zamanitajeddin et al., 2024; Kömen et al., Nat. Comm. 2026; Huang et al., Nat. Comm. 2025) are comprehensively cited with DOIs and primary URLs.

### Point 12: Presentation, layout, and float clipping
- **Hostile Reviewer Argument:** *"Conference submissions often have broken layouts where tables split sentences or push conclusions past page limits."*
- **Manuscript Defense (Layout QA):**  
  - Table 5 appears before Section 7.3.  
  - Section 7.3 opening sentence is completely uninterrupted.  
  - Proposition 2 and Proof are contiguous.  
  - Main text ends on Page 12; References begin on Page 13.  
  - Passed 100% of automated compliance tests (`test_paper_pdf_compliance.py`).
