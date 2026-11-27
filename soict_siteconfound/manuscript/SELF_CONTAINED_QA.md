# Self-Contained Submission QA Report

**Paper Title**: Support-Aware Model Comparison in Multi-Site Pathology Benchmarks  
**Venue**: SOICT 2026 (Springer CCIS / LNCS Format)  
**Submission Mode**: Single PDF Submission  
**Date**: 2026-09-21  

---

## SUBMISSION
- **Single PDF sufficient**: **Yes** (The submission paper is 100% self-contained; no reviewer reliance on an external supplement is required to evaluate any major claim or verify evidence).
- **Main content $\le$ 12 pages**: **Yes** (Main content occupies exactly 12 pages; Section 8 Discussion and Limitations, Section 9 Conclusion, and Disclosure of Interests conclude cleanly on page 12).
- **References start page 13 or later**: **Yes** (References begin at the top of page 13 and span pages 13–15).

---

## SUPPLEMENT DEPENDENCY
- **Essential supplement dependencies remaining**: **0** (All critical and primary empirical evidence, protocols, and numerical envelopes are embedded directly in the main text).
- **“Supplementary Table” references remaining**: **None** (List: empty).
- **“Supplementary Sec.” references remaining**: **None** (List: empty).
- **Other supplement references in main text**: **0** (Audited via case-insensitive regex search for `supplement|table s|sec\. s|appendix`; 0 matches).

### Specific Evidence Self-Containedness Summary:
1. **Simulation Predictor Pairs (Sec. 5.2)**: Main text explicitly defines the three pairs: (i) full-feature versus biological-only predictors, (ii) a predictor versus a bootstrap refit, and (iii) a predictor versus a site-dependent prediction inversion.
2. **Patho-Bench Audit (Sec. 6.1)**: Self-contained reporting in main text of 95 task splits across 33 datasets (none directly provides acquisition site metadata; 47 potentially joinable, 48 unresolved).
3. **Model Checkpoint Provenance (Sec. 7.1)**: Full official provenance for MahmoodLab/UNI2-h (ViT-H/14-reg8, 1,536-dimensional embeddings) and Mamba-based MIL-A/MIL-B ablations contained in main text with formal citations.
4. **Brier Utility Robustness Check (Sec. 7.1)**: Self-contained numerical envelopes for all primary pairs under both targets (e.g., MIL-A vs MIL-B gives $[-0.629, 0.626]$ under raw TSS and $[-0.385, 0.380]$ under institution grouping; all primary envelopes contain zero).
5. **ABMIL Architecture Robustness Check (Sec. 7.1)**: Self-contained numerical envelopes under both targets (e.g., ABMIL vs MIL-A gives $[-0.623, 0.633]$ under raw TSS and $[-0.375, 0.391]$ under institution grouping; all six pairwise envelopes contain zero).
6. **Site-Probe Protocol (Sec. 7.1)**: Self-contained protocol details embedded directly: patient-disjoint linear probe using 5-fold StratifiedGroupKFold on frozen mean-pooled UNI2-h slide embeddings within subtype, balanced accuracy 0.915 (LUAD) and 0.901 (LUSC) on sites with $\ge 10$ patients (chance 0.067 and 0.063).

---

## LAYOUT
- **Table 1 reading order**: **Yes** (Introduced by *"Table 1 reports the full grid."* before Table 1 appears at the bottom of page 6, followed by *"At $\rho \ge 0.4$, pooled comparisons favor..."*).
- **Table 2 split fixed**: **Yes** (The sentence *"However, all 68 lung and 55 kidney raw Tissue Source Site (TSS) codes are label-pure..."* is completely continuous on page 7; Table 2 appears cleanly as a top float on page 8 without splitting any sentence).
- **Table 3 fully visible**: **Yes** (All 5 rows—$Q_{\rm obs}$, $Q_{0.5}$, $Q_{\rm sw}$, Uniform raw TSS, Uniform institution—are fully visible within page margins on page 8, ordered: target-definition paragraph $\to$ Table 3 $\to$ continuous $Q_\lambda$ sensitivity paragraph $\to$ metadata stress-test paragraph).
- **Table 4 placement correct**: **Yes** (Appears at bottom of page 9 following the TCGA-Lung results paragraph; does not split prose).
- **Table 5 placement correct**: **Yes** (Belongs to and appears in Sec. 7.2 on page 11).
- **Section 7.3 opening sentence uninterrupted**: **Yes** (Continuous text on page 11).
- **Proposition 2 + Proof contiguous**: **Yes** (Proposition 2 statement and its complete proof appear contiguously on page 11 without intervening floats).
- **Figure 2 placement correct**: **Yes** (Placed on page 12 following Table 6; does not interrupt any sentence).

---

## CITATIONS
- **Unresolved citations (`[?]`)**: **0**
- **Unresolved references (`??`)**: **0**
- **Citation resolution verified**:
  - `ilse2018abmil`: Resolved (ref [30])
  - `mahmoodlab2025uni2h`: Resolved (ref [28])
  - `filiot2023phikon`: Resolved (ref [31])
  - `jalaldoust2024partial`: Resolved (ref [16])
  - `mishra2025odd`: Resolved (ref [17])
  - `zhang2025pathobench` / `pathobenchhf`: Resolved (refs [27], [18])
  - `dantarepo`: Resolved (ref [26])

---

## FINAL VERDICT
**READY FOR SINGLE-PDF SUBMISSION**
