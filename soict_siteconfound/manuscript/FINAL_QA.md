# FINAL QUALITY ASSURANCE REPORT

**Manuscript**: *Support-Aware Model Comparison in Multi-Site Pathology Benchmarks*  
**Venue**: SOICT 2026 (Springer CCIS / LNCS format)  
**Date**: September 20, 2026  
**Status**: Final Submission-Readiness Correction Pass  

---

## 1. Submission Verification Summary

### AUTHORS/AFFILIATION
- **restored**: yes
  - Author: Tuan Minh Tran (single author)
  - Running head: `\authorrunning{T. M. Tran}`
  - Affiliation: Posts and Telecommunications Institute of Technology, Hanoi, Vietnam (lab name removed)
  - Verified email: `minhtt.b23cc113@stu.ptit.edu.vn`
  - Page 1 visual balance: Title, author, affiliation, email, abstract, keywords, and Introduction start cleanly.

### CITATIONS
- **positivity citation fixed**: yes
  - Text updated: *"The statistical basis is classical positivity and overlap [3, 19] together with partial identification [10, 17]; we do not claim a new bounding theory."*
  - Mapped to: [3] D'Amour et al., [19] Petersen et al., [10] Imbens & Manski, [17] Manski.
- **Ref [5] QA note removed**: yes
  - `filiot2023phikon` note field removed entirely from `references.bib`. Standard bibliographic metadata retained.
- **Ref [20] completed**: yes
  - `polo2024weak` completed with: *Advances in Neural Information Processing Systems 37 (NeurIPS 2024), 135704–135740 (2024), DOI: 10.52202/079017-4309*.
- **citation groups sorted**: yes
  - All numeric citation groups are strictly in ascending order: `[4, 8, 14]`, `[10, 17]`, `[3, 19]`, `[1, 18]`, `[7, 23]`, `[16, 25]`, `[11, 15, 21]`.
  - Global `\usepackage{cite}` loaded and all `.tex` citation keys manually sorted.
- **undefined citations**: 0
  - Zero unresolved citations (`??` or `[?]`).
- **commit hashes verified**: yes
  - DANTA-MIL (`d3cf44df27937e6581c574337142f3e8e40a82f9`) verified via GitHub API (HTTP 200).
  - Patho-Bench (`60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387`) verified via Hugging Face API (HTTP 200).

### LAYOUT
- **Table 1 no longer splits a sentence**: yes
  - Section 4 finishes completely at the bottom of Page 5 (*"...generic envelope."*).
  - Section 5 starts at the top of Page 6. Table 1 sits at the bottom of Page 6 within Section 5.1.
- **Tables 2–3 no longer split a sentence**: yes
  - Section 6.1 finishes completely at the bottom of Page 7 (*"...site information elsewhere."*).
  - Tables 2 & 3 appear at the top of Page 8, followed by Section 6.2 heading and text.
- **Figure 2 no longer splits a sentence**: yes
  - Section 7.3 finishes completely at the bottom of Page 11 (*"...access and costs."*).
  - Figure 2 appears at the top of Page 12, followed by Section 8, Section 9, and Disclosure of Interests.
- **Page budget strictly preserved**: exactly 14 pages total (Pages 1–12 main content; Pages 13–14 references).

### NUMBERS
- **Fig.2/Table 6 consistent**: yes
  - Mass-greedy: AUWBC 0.2486 (displayed 0.249 in Fig. 2, Table 6: 0.2486, text: 0.2486, certified at budget 10 = 18.8%).
  - Missing-first: AUWBC 0.2847 (displayed 0.285 in Fig. 2, Table 6: 0.2847, text: 0.2847, certified at budget 10 = 13.2%).
  - Uniform-cell: AUWBC 0.2898 (displayed 0.290, 14.7%).
  - Target-weighted: AUWBC 0.3110 (displayed 0.311, 13.5%).
  - Uniform-slide: AUWBC 0.3192 (displayed 0.319, 11.1%).
  - Text maintains: *"Mass-greedy lowers five-cell AUWBC from 0.2847 to 0.2486..."*
- **all repeated values checked**: yes
  - 0.500, 0.171, 0.628, 0.383, 0.053, 21.0%, 427 masks, 252 five-cell masks, 64,050 trajectories, 18.8%, 13.2%, 0.2486, 0.2847, 0.2898, 0.3110, 0.3192, 81.2% verified across Abstract, Tables 1–6, Figures, and text.

### FIGURES
- **Fig.1 readable**: yes (vector PDF, 0.82\linewidth, placed near end of Introduction on Page 2 directly after contributions and before Section 2, clear 3-stage CABV workflow, no embedded caption).
- **Fig.2 readable**: yes (vector PDF, 0.88\linewidth, clean academic layout, unclipped axis labels).
- **omega vs W_b distinction preserved**: yes (Fig. 1 panel 3: *"shrink W_b"*, text: Eq. (7) vs Eq. (2)).

---

## 2. Invariant Scientific Properties Preserved
- Conservative phrasing preserved: *"support-certified"*, *"finite-reference ordering"*, *"not a population confidence interval"*, *"does not identify causal confounding"*, *"width-optimal"*, *"same-registry audit"*, *"unresolved does not mean equivalent"*.

---

## 3. Final Verdict
# **READY FOR SUBMISSION**
