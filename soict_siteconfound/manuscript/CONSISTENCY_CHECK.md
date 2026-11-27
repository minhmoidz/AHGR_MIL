# Consistency check

## Tables and figures

| Item | Artifact cross-check | Result |
|---|---|---|
| Table 1 — controlled simulation | `tables/tab_final_simulation.tex`, frozen simulation outputs | 50 trials per rho; omega, reversals, resolution and regret agree. |
| Table 2 — metadata certificates | `tables/tab_certificate.tex`, metadata audit artifacts | Lung 946 patients/1,043 slides/68 TSS/2 labels; Kidney 894/924/55/3; units and external rows agree. |
| Table 3 — target sensitivity | `results/revision_target_q/target_summary.csv` and `pairwise_target_sensitivity.csv` | All five rows, envelopes, missing masses, 0/3 resolved pairs and candidate sets agree after rounding. |
| Table 4 — TCGA predictors | `tables/tab_consequence.tex`, OOF predictions | Pooled/seen/unseen values, envelopes and fold-mixture omega agree; 0/6 pairs certified. |
| Table 5 — masked reference | `tables/tab_final_masking.tex`, mask artifacts | Masks 10/45/120/252 = 427; k=5 reversals 53/252 = 21.0%; 0 CABV declarations. |
| Table 6 — reveal replay | `tables/tab_final_decision.tex`, decision manifest | 64,050 trajectories; 18.8% vs 13.2%; AUWBC 0.2486 vs 0.2847; all rows agree. |
| Figure 1 | `make_certification_overview.py` and decision rule | Axes and regions encode A if observed contribution > omega+delta, B below its negative, unresolved otherwise. |
| Figure 2 | decision replay artifact | x = additional slides; y = support-certified fraction; same 252 masks and 30 seeds; fixed target and margin. |

## Key numerical cross-checks

- TCGA-Lung raw/institution registry missing mass: 0.500/0.170732.
- Corresponding fold-mixture missing mass: 0.627938/0.382922.
- Q_obs fold-mixture missing mass: 0.051802; Q_alpha=0.5: 0.339870; site-marginal/label-balanced: 0.525901.
- Brier utility: 0/3 resolved pairs for both reported targets.
- PathoROB complete slide-equal accuracy: 0.9644326 versus 0.9111; gap 0.0533726.
- Masked-reference and reveal sections use exactly the same slide-equal estimand.
- Simulation abstention macro-average: 84.3% over the 32 blocks where defined.

## Build and reference checks

- `paper.pdf`: 14 pages, A4; body and disclosure end on page 12; references occupy pages 13–14.
- `supplementary.pdf` builds successfully and uses the same author identity as the main paper.
- No undefined citations, undefined references, `[?]` or `??` appear in the final PDF/log.
- All 25 bibliography entries are resolved; citation provenance remains in `CITATION_AUDIT.csv`.
- Numeric references follow first-citation order while retaining Springer LNCS entry formatting.
- Targeted test suite: 40 passed.

## Unresolved limitations

- No matched five-fold independent MIL-family predictions are available; fold-0-only artifacts were excluded.
- No UNI2-h checkpoint hash is available, and historical training-source provenance is incomplete.
- No evaluated target is externally validated as a deployment distribution.
- The present theorem does not cover AUROC.
- These are disclosed limitations, not internal inconsistencies.
