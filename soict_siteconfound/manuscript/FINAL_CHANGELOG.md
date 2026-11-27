# Final changelog

| Issue | What changed | Evidence | Location in paper | Why this improves acceptance |
|---|---|---|---|---|
| Novelty positioning | Defined CABV as an operational support-certification layer and explicitly denied invention of positivity or partial-identification theory | [INTERPRETATION] Existing theory and workflow | Abstract; Introduction; Related Work; Discussion | Makes the contribution concrete and defensible |
| Accuracy-only scope | Rewrote the target functional for bounded additive utility in [0,1]; accuracy is a special case; AUROC is explicitly excluded | Mathematical derivation; [NEW VERIFIED RESULT] Brier utility artifacts | Sec. 3 and Supplement | Extends the valid metric class without overclaiming |
| Target-Q dependence | Added registry-mixture, convex-mixture, site-marginal/label-balanced, raw-uniform and institution-uniform targets | [NEW VERIFIED RESULT] `results/revision_target_q/*.csv` | Sec. 6.2, Table 4, Supplement | Answers the clinical/deployment-target objection transparently |
| CABV conservativeness | Added the exact certification geometry and stated that CABV is not optimized for selection rate | [EXISTING RESULT] 84.3% abstention and slide-reveal replay | Fig. 1; Secs. 5.2, 7.2–7.3, 8 | Explains when and why abstention occurs and how evidence can resolve it |
| Model breadth | Preserved only protocol-matched five-fold predictors; excluded fold-0-only ACMIL/IBMIL/MambaMIL/GMMamba artifacts | Repository audit | Secs. 1, 7.1 and 8 | Avoids presenting unmatched artifacts as independent validation |
| PathoROB interpretation | Made slide-equal target and aggregation explicit; emphasized controlled finite-reference status and that abstention does not predict the winner | [EXISTING RESULT] 5,459 patches, 28 slides, 427 masks | Secs. 7.2–7.3 | Prevents estimand ambiguity and replication overclaim |
| Site terminology | Described TSS as an administrative site proxy and institution mapping as an estimand change | [EXISTING RESULT] 0.500 versus 0.171 registry missing mass | Sec. 6.2 and Discussion | Aligns empirical claims with metadata semantics |
| Certification terminology | Retained “support-certified” for plug-in envelopes and reserved confidence guarantees for the stated Bernoulli construction | Theorem assumptions and CV dependence | Secs. 3.3, 7 and Supplement | Prevents population-confidence overinterpretation |
| Bibliography | Retained the clean 25-entry verified bibliography; no citation was guessed | `CITATION_AUDIT.csv` | Entire manuscript | Removes unresolved citation risk |
| Citation numbering | Kept Springer LNCS reference formatting but numbered entries by first appearance in the manuscript | Same 25 verified BibTeX records; no key or metadata changed | Entire manuscript and `splncs04-unsrt.bst` | Makes the numeric citation sequence readable without altering provenance |
| Page budget | Replaced Figure 1, compressed target results, and placed full sensitivity in the supplement | Final PDF inspection | Entire manuscript | Body/disclosure end on page 12; references start page 13 |
| Supplement identity | Aligned the supplementary title/author block with the main manuscript | Existing `FINAL_QA.md` and main source | `supplementary.tex` | Removes a submission-package inconsistency |

No new model was trained. The new analyses are deterministic, post-hoc evaluations of frozen predictions and are labeled as such.
