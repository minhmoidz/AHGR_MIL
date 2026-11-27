# CHANGELOG: Final Scientific + Scholarly Positioning Pass

**Manuscript:** Support-Aware Model Comparison in Multi-Site Pathology Benchmarks  
**Venue:** SOICT 2026 (Springer CCIS / LNCS Format)  
**Date:** September 21, 2026  

---

## 1. Summary of Changes

### P0 — Float Placement and Layout Integrity
- **Table 5 Relocated Before Section 7.3:** Table 5 source code was positioned immediately at the end of Section 7.2 and before `\FloatBarrier \subsection{From Additional Evidence to a Certified Decision}`. In the compiled PDF, Table 5 appears at the top of Page 11, followed immediately by the Section 7.3 heading and the continuous, unbroken opening paragraph of Section 7.3.
- **Continuous Section 7.3 Opening Paragraph:** Ensured that the sentence `"This exploratory slide-reveal replay ... Its estimand is exactly (6): uniform center-label mass ..."` is completely uninterrupted by any float.
- **Strict Contiguity of Proposition 2 and Proof:** Ensured Proposition 2 (Width-optimal reveal order at equal slide cost) and its Proof remain strictly contiguous on Page 11 without any intervening float or page break.
- **Table 6 and Figure 2 Placement:** Placed after the Proof at the top of Page 12, followed by the slide-reveal replay results paragraph, Section 8 (Discussion and Limitations), Section 9 (Conclusion), and the Disclosure of Interests statement.
- **Strict 12-Page Budget Compliance:** All main text, figures, tables, conclusion, and disclosure statements terminate cleanly on Page 12 (`test_paper_pdf_compliance.py` passes 100%). References begin on Page 13 and finish on Page 15.

### P0 — Supplementary Material and Traceability
- **Self-Contained Numerical Envelopes in Main Text:**
  - **ABMIL Robustness Check:** Added representative quantitative envelope to main text Section 7.1: `"e.g., ABMIL vs MIL-A has envelope $[-0.623, 0.633]$ under raw TSS, and $[-0.375, 0.391]$ under institution; all six pairwise envelopes contain zero; Supplementary Table S1"`.
  - **Brier-Utility Functional Check:** Added representative quantitative interval to main text Section 7.1: `"e.g., MIL-A vs MIL-B has envelope $[-0.629, 0.626]$ with $\bar\omega=0.628$ under raw TSS, and $[-0.385, 0.380]$ with $\bar\omega=0.383$ under institution; all envelopes contain zero; Supplementary Table S2"`.
- **Patho-Bench 95-Split Audit Breakdown:** Added Section 6 and Table S5 to `supplementary_content.tex`, explicitly enumerating the audit classification of all 95 task splits across 33 datasets (0 explicit field, 0 derivable ID, 47 joinable candidate unverified, 48 unresolved). Referenced `results/revision_v3/pathobench_audit_v2.csv` in both main text and supplement.

### P1 — Scholarly Positioning and Related Work
- **Closest Related Work Integrated:** Added and cited primary literature in Section 2 (Related Work):
  - Jalaldoust, Bellot, Bareinboim (*Partial Transportability for Domain Generalization*, NeurIPS 2024): bounds predictive performance in unseen domains using causal diagrams and structural assumptions.
  - Mishra & Liu (*ODD: Overlap-aware Estimation of Model Performance under Distribution Shift*, UAI 2025): bounds target performance via disagreement bounds and learned target-overlap domain classifiers.
  - Precisely articulated the distinction: CABV addresses pre-ranking benchmark validation given a declared discrete site-label target $Q$, propagating unsupported target mass directly into a pairwise comparison envelope and abstention rule without requiring causal transport models or learned overlap estimators.
- **Novelty Positioning Sharpened:** Consistently framed CABV as operationalizing overlap and partial identification as a pre-ranking benchmark validation step, avoiding claims of "novel bounding theory" or "general causal solution".
- **Method Renaming to Coverage-Aware:** Updated method nomenclature from "Confounding-Aware Benchmark Validation" to "Coverage-Aware Benchmark Validation (CABV)" across abstract and introduction to eliminate unnecessary causal-defense burdens while preserving the established acronym CABV and project consistency.

### P1 — Provenance and Metric Precision
- **UNI2-h Checkpoint Provenance:** Clarified checkpoint metadata in Section 7.1 and Supplementary Section S3: `"We use the January-2025 UNI2-h release (MahmoodLab/UNI2-h; ViT-H/14-reg8), with 1,536-dimensional embeddings; the associated model card cites the original UNI study."`
- **Ambiguous "Confidence" Removed:** Replaced ambiguous phrasing with exact metric: `"Mean maximum predicted-class probability remains high (0.997 for MIL-A versus 0.995 for MIL-B)."`
- **Site-Probe Protocol Clarified:** Replaced brief probe description with explicit minimal protocol: `"A patient-disjoint linear probe (5-fold StratifiedGroupKFold on frozen mean-pooled UNI2-h slide embeddings) within each subtype recovers TSS with balanced accuracy 0.915 and 0.901 on the eligible LUAD and LUSC subsets (sites with $\ge 10$ patients; chance 0.067 and 0.063; protocol in Supplementary Sec. S3)."`

### P2 — Scientific Language and Reproducibility
- **Reproducibility Statement in Discussion:** Added concise, qualified reproducibility disclosure: `"The accompanying archive reproduces the reported tables, figures, target-sensitivity analyses, and decision audits from frozen artifacts; it does not reproduce foundation-model training."`
- **Simulation Wording Precision:** Replaced `"true gaps"` with `"balanced-reference gaps"` in Section 5.1 to prevent implying that Monte Carlo finite estimates represent exact ground truth.
- **Conservativeness of Sampling Bound:** Added transparent acknowledgment following equation (5) in `theory_final.tex`: `"This construction is intentionally conservative and transparent; paired difference intervals could yield tighter sampling-aware envelopes and are left for future work."`
- **Repository Commit SHAs:** Restored full 40-character commit SHAs for DANTA-MIL (`d3cf44df27937e6581c574337142f3e8e40a82f9`) and Patho-Bench (`60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387`) in `references.bib` with access date notes.

---

## 2. Files Modified

| File | Type | Changes |
|---|---|---|
| `manuscript/body_final.tex` | LaTeX source | Float relocation (Table 5 before Sec 7.3), layout enlargement parameters, related work paragraph, UNI2-h provenance, exact probability metric, probe protocol, simulation wording, reproducibility statement. |
| `manuscript/abstract_revised.tex` | LaTeX source | Coverage-Aware Benchmark Validation (CABV) terminology. |
| `manuscript/theory_final.tex` | LaTeX source | Conservativeness note on Clopper-Pearson / Bonferroni bounds. |
| `manuscript/supplementary_content.tex` | LaTeX source | Added Section 6 and Table S5 (Patho-Bench 95-split audit breakdown). |
| `manuscript/references.bib` | BibTeX | Added `jalaldoust2024partial`, `mishra2025odd`, `mahmoodlab2025uni2h`; restored full commit SHAs for `dantarepo` and `pathobenchhf`. |
| `soict2026_paper.pdf` | PDF | Compiled final manuscript (12 pages main content, 15 pages total). |
| `soict2026_supplementary.pdf` | PDF | Compiled final supplementary document (9 pages). |
