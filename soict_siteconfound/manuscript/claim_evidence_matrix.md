# Claim–Evidence–Citation matrix (SOICT 2026 submission)

Built 2026-09-04, before prose drafting. Every row must resolve to (a) an
artifact path under `soict_siteconfound/results/` for empirical claims, or
(b) a verified citation key in `references.bib` for literature claims.
Rows marked **NOT CLAIMED** are recorded so that the drafted text can be
checked against them.

**Revision v5 update (2026-09-09).** The new evidence is frozen in
`results/revision_v5/`: complete E8 enumeration uses 427 fixed metadata-only
masks, two targets, both within-cell weightings, four unchanged policies and
30 shared seeds; it does **not** support target-weighted superiority. The
single added encoder is non-gated Phikon, selected before performance
inspection; it has explicit-ID features, a train-only head, and frozen
reference predictions. These masks/seeds are not independent patients or
cohorts, Phikon is not a leaderboard/clinical-generalization claim, and
finite-reference widths are not representation-quality evidence.

Statistical unit: patient, unless a row explicitly says slide or patch.
Fold dispersion is a sample standard deviation (ddof = 1), matching
`site_probe_summary.json`.

**Revised 2026-09-05** after the ten-pass adversarial review (B5, C10-C12,
E9-E14 added). **Revised again 2026-09-05/06 across four reviewer rounds**:
round 1/2 fixed R01/R02/R04/R05 (theorem population/plug-in conflation, the
site-only exact-value result, the domain-resolution pushforward bug) and
built W3 (CLI)/W4 (inference engine) from scratch; round 3 fixed a silent
bootstrap-denominator bug, ran and reported a null-simulation calibration
check that did NOT reach nominal coverage (so no p-value/Holm correction
survives anywhere in this matrix), fixed a CLI circularity bug in SITE_ONLY,
and reran the E5.1 simulation and E5.2 Patho-Bench audit with corrected
methodology. Rows superseded across these rounds keep their old text with a
**SUPERSEDED**/**PARTIALLY SUPERSEDED** marker and the corrected value, rather
than being silently deleted, so the before/after is auditable in place. New
rows this pass: B10-B11, D9-D13 (domain-resolution audit), D14-D17
(Patho-Bench v2 audit), C13-C16 (E5.1 final simulation), E20 (registry-vs-OOF
omega distinction), F8-F10, G8-G9.

**Round 4 (2026-09-06, this pass).** Three more `cabv_cli.py` bugs found and
fixed (multi-slide registry crash, swapped-domain silent pass, zero-padded
code coercion — see `IMPLEMENTATION_REPORT.md`'s Round 4 section and
`issue_tracker.csv` R08; these are CLI-correctness fixes, not claim rows, so
tracked there rather than duplicated here). Theory Sect. 3 was consolidated
into ONE `Proposition 1` (sufficiency + necessity as two labelled parts) plus
three renumbered corollaries (`Corollary 1` = exact value under X-invariance,
formerly called "Proposition 2" in earlier rounds; `Corollary 2` = split
invariance; `Corollary 3` = identified region + plug-in remark) — every row
below that said "Prop. 2" has been corrected to "Corollary 1" to match.
`paper.tex` §4 (CABV) was rewritten to state, correctly, that the certificate
now has TWO schemas (inner `cabv-2.0` metadata certificate; outer `cabv-3.0`
CLI envelope that optionally adds a model-dependent `prediction_evaluation`
object) — the previous manuscript text named only `cabv-2.0` and claimed CABV
"never reads model outputs" without the now-necessary qualifier that this is
true of the metadata stage only, not the optional prediction-evaluation
stage added in W3 (new row E21). Table 1 was rebuilt from the corrected E5.1
artifact (`monte_carlo_se_final_seed_first_CORRECTED.csv`) as the paper's
PRIMARY simulation result; the original 4,500-configuration sweep (C2-C5)
is no longer `\rawinput` by `paper.tex` and now lives only under
`manuscript/tables/legacy/` (new row C17). Two real citations were added and
verified before use (not invented): Imbens & Manski 2004 (Econometrica,
confidence intervals for partially identified parameters) and Polo et al.
2024 (NeurIPS, partial identification for weak-supervision evaluation) — new
rows A25-A26. The manuscript body was trimmed from 15 to 12 pages (new row
H5); a stale hardcoded "Prop.~2" citation inside `build_tables.py`'s
`table_consequence()` (row E17's underlying table generator) was also found
and fixed to a real `\ref{prop:site-only}` so it can never drift out of sync
with the theorem numbering again.

---

## A. Literature / positioning claims

| # | Claim in paper | Evidence | Citation key | Status |
|---|---|---|---|---|
| A1 | TCGA slides carry site-specific digital histology signatures that a deep model can detect and that affect accuracy and bias | Howard et al., Nat Commun 12:4423 (2021) | `howard2021site` | VERIFIED |
| A2 | Networks predict the TCGA acquisition site from images without being trained for it (DenseNet 70%, KimiaNet 86%) | Dehkharghanian et al., Diagn Pathol 18:67 (2023) | `dehkharghanian2023biased` | VERIFIED |
| A3 | Pathology foundation-model embeddings still carry hospital signatures not removed by stain normalisation | Kömen et al., arXiv:2411.05489 (2024) | `komen2024batch` | VERIFIED |
| A4 | A benchmark (PathoROB) measures medical-centre robustness of 20+ pathology foundation models with a robustness index, average performance drop and clustering score, and evaluates robustification | Kömen et al., Nat Commun 17:5218 (2026) | `komen2026pathorob` | VERIFIED |
| A5 | Existing work already improves cross-domain generalisation and fairness of pathology foundation models via task-specific information bottleneck (FLEX) | Huang et al., Nat Commun 16:11485 (2025) | `huang2025flex` | VERIFIED |
| A6 | Patho-Bench releases canonical train–test splits for 95 tasks across 33 public datasets | Zhang et al., arXiv:2502.06750 (2025) + HF dataset commit `60fde3a…` | `zhang2025pathobench`, `pathobench2025hf` | VERIFIED |
| A7 | Shortcut learning is a general failure mode of deep networks | Geirhos et al., Nat Mach Intell 2:665 (2020) | `geirhos2020shortcut` | VERIFIED |
| A8 | Leakage is a widespread cause of irreproducible ML-based science | Kapoor & Narayanan, Patterns 4:100804 (2023) | `kapoor2023leakage` | VERIFIED |
| A9 | Medical-imaging models can generalise poorly across hospitals because of site-correlated signals | Zech et al., PLOS Med 15:e1002683 (2018) | `zech2018variable` | VERIFIED |
| A10 | Positivity/overlap is a precondition for identifying a standardised functional; violations are structural or random | Petersen et al., Stat Methods Med Res 21:31 (2012); D'Amour et al., J Econom 221:644 (2021) | `petersen2012positivity`, `damour2021overlap` | VERIFIED |
| A11 | Transporting an estimand to a different population requires explicit assumptions beyond the observed data | Pearl & Bareinboim, Stat Sci 29(4) (2014); Bareinboim & Pearl, PNAS 113:7345 (2016) | `pearl2014transportability`, `bareinboim2016fusion` | VERIFIED |
| A12 | Estimand selection under limited overlap is an active statistical question with a bias/estimand-mismatch trade-off | Barnard et al., Biometrics 82:ujag014 (2026) | `barnard2026estimand` | VERIFIED |
| A13 | Declaring the target quantity before analysis is standard regulatory practice (estimand framework) | ICH E9(R1) addendum (2019/2020) | `ich2020estimands` | VERIFIED |
| A14 | Batch effects are a widespread and critical confounder in high-throughput biology | Leek et al., Nat Rev Genet 11:733 (2010) | `leek2010batch` | VERIFIED |
| A15 | Cluster-robust inference is required when observations are grouped | Cameron & Miller, J Hum Resour 50:317 (2015) | `cameron2015cluster` | VERIFIED |
| A16 | Attention-based MIL and its successors are the standard WSI classification family | Ilse et al., ICML 2018; Lu et al., Nat Biomed Eng 5:555 (2021); Shao et al., NeurIPS 34 (2021) | `ilse2018abmil`, `lu2021clam`, `shao2021transmil` | VERIFIED |
| A17 | UNI is a general-purpose pathology foundation model; UNI2-h is its released successor checkpoint | Chen et al., Nat Med 30:850 (2024) | `chen2024uni` | VERIFIED (paper); UNI2-h checkpoint identity from local feature provenance, described as "the released UNI2-h checkpoint" |
| A18 | TCGA and the GDC are the source of the audited registries and of the TSS barcode field | Weinstein et al., Nat Genet 45:1113 (2013); Grossman et al., NEJM 375:1109 (2016) | `weinstein2013tcga`, `grossman2016gdc` | VERIFIED |
| A19 | CAMELYON and the Tolkach ESCA cohort are the primary sources behind two PathoROB control designs | Bejnordi et al., JAMA 318:2199 (2017); Litjens et al., GigaScience 7:giy065 (2018); Tolkach et al., Lancet Digit Health 5:e265 (2023) | `bejnordi2017camelyon`, `litjens2018camelyon`, `tolkach2023esca` | VERIFIED |
| A20 | Adaptive/equal-mass binning is an established way to measure calibration error | Guo et al., ICML 2017; Nixon et al., arXiv:1904.01685 (2019) | `guo2017calibration`, `nixon2019calibration` | VERIFIED — cited only where the manuscript explains why ECE is *not* reported |
| A21 | Case-level splitting is the established convention: CLAM assigns all slides of a case to one partition and cross-validates at case level; TransMIL evaluates TCGA-NSCLC the same way; Patho-Bench distributes canonical patient-level splits for 95 tasks | Lu et al., Nat Biomed Eng 5:555 (2021), methods; Shao et al., NeurIPS 34 (2021); Zhang et al., arXiv:2502.06750 | `lu2021clam`, `shao2021transmil`, `zhang2025pathobench` | VERIFIED — fixes review finding C5 |
| A22 | The inference from TCGA's multi-institution composition to generalization is drawn explicitly in the literature — quoted verbatim from CLAM, which backs it with two independent institutional cohorts that most reusers of the same splits lack | Lu et al., Nat Biomed Eng 5:555 (2021): "datasets ... curated from multiple institutions ... and a diverse patient distribution (for example, TCGA) are sufficient to develop ... models capable of generalization" | `lu2021clam` | VERIFIED — quote read from the PMC full text 2026-09-04; **not** presented as an error by CLAM |
| A23 | Clinical prediction modelling answers the same problem with internal–external (leave-one-cluster-out) validation | Steyerberg & Harrell, J Clin Epidemiol 69:245 (2016) | `steyerberg2016validation` | VERIFIED — fixes review finding M14 |
| A24 | When positivity fails the target is bounded rather than lost (partial identification) | Manski, Int J Approx Reason 39:151 (2005) | `manski2005partial` | VERIFIED — supports Corollary 3 |
| A25 | **New (round 4).** The plug-in identified-region estimate is not a confidence interval and carries no stated coverage probability; a genuine confidence set for a partially identified parameter is a distinct, harder object requiring an explicit sampling model | Imbens & Manski, Econometrica 72(6):1845-1857 (2004) | `imbensmanski2004` | VERIFIED — DOI/venue/pages confirmed via web search before citing, real bib entry added this round |
| A26 | **New (round 4).** Closest prior application of partial identification to model evaluation specifically (not treatment effects): bounds an evaluation metric from proxy labels of unknown reliability via Frechet bounds, framing evaluation as an interval rather than forcing a point estimate | Polo, Maity, Yurochkin, Banerjee & Sun, NeurIPS 2024 (arXiv:2312.04601) | `polo2024weak` | VERIFIED — authors/venue/arXiv id confirmed via web search before citing; CABV differs by bounding from exact labels under structurally incomplete site--label support, not from unreliable proxy labels |
| A27 | Phikon is a pathology-pretrained ViT feature extractor trained by masked-image self-supervision | Filiot et al., medRxiv 2023.07.21.23292757; pinned official model card | `filiot2023phikon` | VERIFIED from the downloaded official model card at pinned revision `057cc029...`; used only to identify the encoder and training approach |

**NOT CLAIMED (novelty boundary).** The paper must not claim as new: that
foundation models encode site; that TCGA has site signatures; that site
shortcuts degrade unseen-centre performance; synthetic site–label correlation
as an experimental device; domain-adversarial learning. A1–A5 own these.

---

## B. Theory claims

| # | Claim | Evidence | Status |
|---|---|---|---|
| B1 | Proposition 1: `R_Q(f)` is nonparametrically identified from `P` only if `Q(s,y)>0 ⇒ P(s,y)>0` | Constructive proof in `theory.md`; reproduced in paper §3 | SELF-CONTAINED, proof included |
| B2 | Corollary 1: a within-site class contrast at site `s` needs both cells at `s`; if every site is single-label, no within-site contrast is supported | Follows from B1 | SELF-CONTAINED |
| B3 | Corollary 2: splitting only re-partitions observed samples, so no split repairs a structural zero | Follows from B1 | SELF-CONTAINED |
| B4 | Support completeness does not establish exchangeability, consistency, measurement validity, transportability or a causal effect of site | Stated as a limitation; supported by `pearl2014transportability`, `bareinboim2016fusion` | VERIFIED (as scope statement, not as a new result) |
| B5 | **Corollary 3 (identified interval):** with loss bounded in [0,1], `P` constrains `R_Q(f)` exactly to `[L, L+ω]` where `ω` is the target mass on unobserved cells, and the bounds are sharp | Proof endpoints attained by the two laws built in Prop. 1; framed as partial identification per `manski2005partial` | SELF-CONTAINED, proof sketch included |
| B6 | Proposition 1 is stated and proved as an **iff**, and the necessity construction varies `P(X\|S,Y)` rather than treating the loss as a free primitive | Paper §3.2 | FIXED 2026-09-05 (review findings M4, M5) |
| B7 | Corollary 3's endpoints are attained **only under a stated proviso** (at each unobserved cell the conditional law of X is unrestricted and f can incur both loss 0 and loss 1); the manuscript no longer asserts sharpness unconditionally, and notes the proviso fails for a degenerate predictor | Paper §3.2 | FIXED round 2 — "sharp" was previously asserted without condition |
| B8 | Accuracy is 1 − R_Q(f) under 0–1 loss, so the same ω bounds a standardized accuracy; the manuscript states this bridge before reporting accuracy intervals | Paper §3.2 | FIXED round 2 — Corollary 3 is stated for risk, tables report accuracy |
| B9 | Corollary 3 is arithmetic and the paper claims no more for it; its value is replacing a verdict with a reportable range | Paper §3.2 | Stated explicitly, pre-empting "is this more than arithmetic?" |
| B10 | **Round-3 fix.** Proposition 1's sufficiency proof is stated purely in terms of the population law `P` and population conditional risk `r_f`; it no longer equates the population estimand with a finite-sample plug-in average `hat_r_f` inside the identification proof (that equality now appears only in a separately-labeled "plug-in estimator" remark after Corollary 3). | `theory.md` v4, "Proposition 1"; `paper.tex` §3.2 proof | FIXED — a reviewer found the round-1/2 proof text still wrote `R_Q(f) = sum Q(s,y) hat_r_f(s,y)`, an identification proof that referenced a sample statistic |
| B11 | **Round-3 fix.** Necessity (Prop. 1') is restated via the achievable range `A_{f,l}(s,y)`: non-identification requires only that this set have more than one point (e.g. a bounded loss varying between 0.2 and 0.8), not that the loss reach exactly 0 and 1; the latter (giving the generic `[0,1]` envelope) is the special case under 0-1 loss with an X-responsive predictor, stated as a special case, not the general rule. | `theory.md` v4, "Proposition 1'"; `paper.tex` §3.2 | FIXED — corrects a residual overclaim in the round-1/2 "cell-separating" condition, which required reaching exactly 0/1 |
| B12 | **New (round 5).** CABV's diagnostic reference default target `q_uniform` is the uniform distribution over the \emph{Cartesian product} of every domain appearing in the registry and every declared task label, INCLUDING (domain, label) combinations never observed together — that inclusion is the entire mechanism by which the certificate can detect a positivity violation at all. The prior manuscript wording ("positive mass on every observed site--label combination") said the opposite of what the code does and would, read literally, make a positivity violation impossible by construction. Also: a restricted/narrower target must state which domain resolution (D0 raw-TSS or D1 documented-institution-name, both terms now defined at first use in Sect. 6.1) it is declared over, since omega is a property of the (target, resolution) pair, not of the target alone. | verified directly against source | `bounds_engine.py::q_uniform` + `_domain_label_grid` (domains = `sorted(registry.domain.unique())`, labels = the full declared label universe, Cartesian product taken over both regardless of observed support) | FIXED — a real code/manuscript mismatch, caught by reading `q_uniform`'s implementation directly rather than trusting the existing prose |

---

## C. Empirical claims — CABV validation

| # | Claim | Number | Artifact | Status |
|---|---|---|---|---|
| C1 | Four known-truth synthetic support scenarios reproduce the declared CABV decisions | 4/4 pass | `results/synthetic_certificate_validation.json` | VERIFIED |
| C2 | Simulation grid: 100 seeds × 5 correlations × 3 biological strengths × 3 site strengths = 4,500 fitted configurations | 4,500 | `simulate_protocol_bias.py`, `results/simulation/simulation_runs.csv` | VERIFIED |
| C3 | Bias of patient-disjoint observed accuracy w.r.t. the site–label standardized target rises 0.000 → 0.478 as ρ goes 0 → 1 | 0.000 / 0.047 / 0.149 / 0.276 / 0.478 | `results/simulation/headline.json` | VERIFIED |
| C4 | Nominal 95% interval coverage of the target falls 0.958 → 0.418 → 0.004 → 0.000 → 0.000 | as listed | same | VERIFIED |
| C5 | Positivity stays complete (1.000) through ρ = 0.75 and only fails (0.500) at ρ = 1.0 — bias and support failure are distinct defects | as listed | same | VERIFIED |
| C6 | Metadata stress: 12,000 replicates = 2 tasks × 5 corruption modes × 6 rates × 200 repetitions | 12,000 rows | `results/metadata_stress/stress_runs.csv` (row count re-derived 2026-09-04) | VERIFIED |
| C7 | Random site noise can manufacture apparent support: Lung structural coverage 0.500 → 0.975 at 40% noise, while ≥5-patient effective coverage is only 0.495 and 1.5% of replicates falsely certify full support | 0.9752 / 0.4950 / 0.015 | `results/metadata_stress/stress_summary.csv` row `lung,random_site_noise,0.4` | VERIFIED |
| C8 | Missingness and fragmentation reduce effective support without changing structural coverage | Lung `mcar_missing` and `site_fragmentation` rows hold structural coverage at 0.500 | same | VERIFIED |
| C9 | Effective (≥5 distinct patients per cell) coverage of the uncorrupted registries is 0.346 (Lung) and 0.206 (Kidney), below their structural 0.500/0.333 | as listed | `results/identifiability_certificates.json` (`effective_support_by_min_patients_per_cell`) | VERIFIED |
| C10 | The identified interval for the declared target has width ω = 0.500 (Lung) and 0.667 (Kidney), **for any predictor** | 0.500 / 0.667 | `results/partial_identification.json` → `registry` | VERIFIED |
| C11 | The simulation headline is quoted at ρ = 0.75 (gap 0.276, CI coverage 0.000) where positivity is still complete — **not** at ρ = 1, where the target is itself unsupported | 0.276 / 0.000 / coverage 1.00 | `results/simulation/headline.json` | VERIFIED — fixes review finding C3 |
| C12 | The reported-minus-target difference is **estimand mismatch**, not estimator bias; the paper does not attribute it solely to the protocol and names the two channels (different estimands; a model trained on a correlated distribution) | qualitative | Framing per `barnard2026estimand`; column renamed "Gap" in Table 1 | FIXED 2026-09-05 (review finding C4) |
| C13 | **New (E5.1, final config, 50 seeds).** A direct cell-standardization estimator's absolute error against the oracle stays flat at 0.010-0.012 across rho in {0,.25,.5,.75} (support complete), vs. the pooled estimator's error growing from 0.012 to 0.278 over the same range | 0.0121/0.0105/0.0098/0.0114 (estimator) vs. 0.0121/0.0472/0.1492/0.2776 (pooled) | `results/revision_v3/simulation_v3/summary_by_rho_final.csv` | VERIFIED — this is a DIFFERENT simulation from C1-C12 (adds an estimator, not just diagnostics), config frozen in `revision_v3/e51_final_config.json` before running |
| C14 | At rho=1 (matching the two local registries' own single-label-per-site structure), support fails on every one of 450 replicates: 8 of 16 target cells missing, envelope width exactly 0.500, matching Corollary 3's analytic prediction for a label-uniform K=2 target | 8/16; 0.500 | same | VERIFIED |
| C15 | **Round-3 fix.** Monte Carlo SE for C13 is computed by averaging the 9 grid points within each seed first (they are correlated at a shared seed, measured mean pairwise correlation 0.62, not independent), then taking SD/sqrt(50) across seed-level means -- NOT by treating all 450 (seed x grid-point) rows as one i.i.d. sample, which understated the SE by roughly 1.2-2.5x on this data | ratio 1.20x-2.48x | `results/revision_v3/simulation_v3/monte_carlo_se_final_seed_first_CORRECTED.csv` vs. `monte_carlo_se_final.csv` (superseded) | FIXED — reviewer-found bug in the initial E5.1 aggregation |
| C16 | **Round-3 fix.** The point-estimator error (support complete) and the envelope-midpoint-heuristic error (support incomplete) are reported as structurally separate statistics, not merged into one "estimator error" column relying on a reader to notice which regime applies | qualitative | `revision_v3/e51_recompute_monte_carlo_se.py` columns `point_error_mean_when_support_complete` / `midpoint_heuristic_error_mean_when_support_incomplete` | FIXED |
| C17 | **New (round 4).** `paper.tex` Table 1 was rebuilt to read directly from the corrected, seed-first E5.1 artifact (`build_tables.py::table_simulation_final`) as the manuscript's PRIMARY simulation table; the original C2-C5 sweep (4,500 configurations, no standardized estimator) is now generated only under `manuscript/tables/legacy/` (`table_simulation_legacy_4500config`) and is no longer `\rawinput` anywhere in `paper.tex` — its one surviving load-bearing fact (95% target-CI coverage collapsing to 0 by rho=0.75 while positivity is complete) is stated in prose with a pointer to the artifact, not reproduced as a full table in the main body | 5-row table matches `monte_carlo_se_final_seed_first_CORRECTED.csv` to the printed 3 decimal places | `build_tables.py` (`BUILDERS` vs. `LEGACY_BUILDERS` dicts); `manuscript/tables/tab_simulation.tex` vs. `manuscript/tables/legacy/tab_simulation_legacy_4500config.tex` | FIXED — this is the "move the near-duplicate legacy simulation table to an artifact" requirement |

---

## D. Empirical claims — registry audits

| # | Claim | Number | Artifact | Status |
|---|---|---|---|---|
| D1 | Local Lung registry: 1,043 slides, 946 patients, 68 TSS, 68/68 single-label, 0 cross-class TSS, positivity coverage 0.500, normalized I(Y;S) = 1.000 | as listed | `results/metadata_audit.json`, `results/identifiability_certificates.json` | VERIFIED |
| D2 | Local Kidney registry: 924 slides, 894 patients, 55 TSS, 55/55 single-label, positivity coverage 0.333, normalized I(Y;S) = 1.000 | as listed | same | VERIFIED |
| D3 | A TSS-only majority lookup fitted on train reaches five-fold mean accuracy 0.862 (Lung) and 0.925 (Kidney) without pixels or features | 0.862 ± 0.040; 0.925 ± 0.027 | `results/tss_only_fivefold.csv`, `results/metadata_audit.json` | VERIFIED **at SLIDE level** — this specific artifact (`tss_only_fivefold.csv`, feeding `tab_registry.tex`) is computed by `audit_metadata.load_task`'s raw slide-level output, not deduplicated to one row per patient; discovered while reconciling against E10's patient-level 0.883. NOT fixed at the source this pass (residual, see `revision_v3/STATUS.md`); the manuscript's own Table 3/consequence-table numbers use the corrected patient-level figure (E10, D3-patient below) instead of this artifact. |
| D3-patient | The SAME TSS-only lookup, computed at patient level (dedup before train/test split) instead of slide level | pooled 0.883 (lung); D0->D1 resolution: 0.883->0.661 (lung), 0.924->0.647 (kidney) | `revision_v3/w1_seen_unseen_d1_rerun.py` -> `results/revision_v3/seen_unseen_d0_vs_d1.csv` (`unit=patient` rows) | VERIFIED — this is the number the manuscript actually reports (Table 3, Sect. 6) |
| D4 | Across the frozen folds, 62.8–83.9% (Lung) and 78.6–86.7% (Kidney) of test slides come from a TSS also present in training, with zero patient overlap | as listed | `results/protocol_validation.json`, `results/identifiability_certificates.json` | VERIFIED |
| D5 | The counterfactual site-invariance evaluable fraction is 0.000 in every fold of both tasks | 0.0 ×10 folds | `results/identifiability_certificates.json` | VERIFIED |
| D6 | An independently released split (DANTA-MIL NSCLC, commit `d3cf44d…`) reproduces the same protocol risk on 946 matched patients: 97.4–99.5% seen-TSS test coverage, no patient overlap, zero training sites with both labels | as listed | `results/danta_nsclc_cabv.json` | VERIFIED — must be labelled *same TCGA population, different split*, not an independent cohort |
| D7 | CABV certifies balanced PathoROB designs (Camelyon, 94/94 TCGA 2×2 quartets, Tolkach ESCA) at positivity coverage 1.000 and flags the aggregate TCGA 4×4 design at 0.750 | as listed | `results/pathorob_cabv_validation.json`, commit `6583cf0…`, per-file SHA-256 recorded | VERIFIED |
| D7-R14 | **Round-5 fix (R14).** `audit_pathorob_metadata.py::observational_registry` assigned `patient_id=slide_id` (a technical necessity so `support_certificate()` can run at all on metadata with no real patient identifier) but this was never surfaced as a caveat, creating a latent risk that a future reader or code change could report a patient-level leakage/support claim for PathoROB that the data cannot actually support. Fixed: the function's docstring/comment states this explicitly; `compact()` gained a defensive assertion that no patient-keyed field (`n_patients`, `patient_overlap`, `effective_support_by_min_patients_per_cell`) is ever included in the PathoROB report; every dataset entry in the output JSON now carries an explicit `"patient_level_checks": "PATIENT_OVERLAP: NOT_ASSESSED..."` note. `paper.tex` Table 2's caption and the Sect. 6.2 prose both now state explicitly that patient overlap is NOT_ASSESSED for the PathoROB (slide/patch-unit) rows, and is only certified for the local registries and DANTA (patient-unit) rows. | qualitative (structural fix + explicit note) | `audit_pathorob_metadata.py` (`PATIENT_LEVEL_NOT_ASSESSED_NOTE`, `compact()`'s defensive assertion); `results/pathorob_cabv_validation.json` (re-run this round, `patient_level_checks` field present, values unchanged: coverage 1.000 for all balanced designs, sha256 confirmed against the pinned commit `6583cf0b0d902c8cc032308262fa3a3befdc0687`); `manuscript/paper.tex` Table 2 caption + Sect. 6.2 | FIXED — closes R14 within scope (the adapter never conflated slide-level and patient-level support in the actually-reported numbers; the fix makes this explicit and structurally defended rather than an implicit accident of `compact()`'s current key list) |
| D8 | **SUPERSEDED (2026-09-06, R11).** The original 0/95 count was based on a column-name allowlist and a 5-row file preview requiring a local repo clone. Round-3 re-ran this over the network (HF dataset API, no local clone) reading all 95 files IN FULL, with a real 4-state classification. The `0/95 EXPLICIT_FIELD` and `0/95 verified DERIVABLE_ID` counts are CONFIRMED by the deeper check; NEW: 47/95 are unverified name-based candidates (mostly CPTAC, which are NOT TCGA barcodes), 48/95 fully unresolved. | 0 EXPLICIT_FIELD; 0 DERIVABLE_ID; 47 candidate; 48 unresolved | `revision_v3/e52_pathobench_audit.py` -> `results/revision_v3/pathobench_audit_v2.csv` (superseding `results/pathobench_readiness/summary.json`, kept for before/after) | SUPERSEDED — the 0/95 headline survives a deeper check, but the manuscript must report the 4-state breakdown, not just "0/95," and must never call the 47 candidates verified |

---

## D-bis. Domain-resolution audit (new, round 2/3, R04)

| # | Claim | Number | Artifact | Status |
|---|---|---|---|---|
| D9 | 123 TSS codes appearing in the two registries were mapped to their official GDC Source Site name via a live network fetch (not from memory); 0 codes were left unmapped | 123/123 mapped, 0 gaps | `results/revision_v3/source_mapping.csv`, `domain_resolution_gaps.csv` | VERIFIED |
| D10 | Several raw TSS codes collapse onto one documented institution name, including cases spanning both classes of a task and both tasks: "Fox Chase" covers TSS 21/64/AK/AL; "St. Joseph's Medical Center (MD)" covers 46/67/AS/AT; 35 further names span 2+ codes each | as listed | same; `revision_v3/source_mapping_review.md` | VERIFIED |
| D11 | Re-evaluating positivity at source-name (D1) resolution lowers omega from 0.500/0.667 (raw TSS, D0) to 0.171/0.476 (lung/kidney) -- a real reduction that does not close the gap | 0.500->0.171 (lung); 0.667->0.476 (kidney) | `revision_v3/w1_domain_resolution_audit.py` -> `results/revision_v3/domain_resolution_audit.csv` | VERIFIED |
| D12 | **Round-3 fix.** Pushing the ORIGINAL D0 target forward through the TSS->D1 map (not declaring a fresh D1-uniform target) attributes only 0.103/0.376 of the original target mass to resolution alone -- computed via the FULL D0 target grid (including zero-count cells), fixing a bug where the previous implementation pushed forward only observed cells and always returned exactly 0 regardless of the actual map | lung 0.10294117647058824; kidney 0.37575757575757557 | `bounds_engine.pushforward_target`; `results/revision_v3/domain_resolution_audit.csv` (`pushforward_omega_from_D0_uniform_target` column) | FIXED — independently verified against a reviewer-computed reference number to full float precision |
| D13 | Re-running the TSS-lookup baseline at D1 resolution LOWERS its patient-level accuracy (0.883->0.661 lung, 0.924->0.647 kidney) even as the seen-site fraction rises, because coarsening merges label-pure codes and mixes their majority labels; 16/123 codes (up to 31.6% of lung patients) resolve to a commercial biospecimen vendor or nonprofit consortium, not a hospital (entity types corrected round 3: International Genomics Consortium is a nonprofit research organization, not a "commercial vendor" as an earlier pass of this audit called it) | as listed | `results/revision_v3/seen_unseen_d0_vs_d1.csv`; `results/revision_v3/source_mapping.csv` (`entity_type` column: `COMMERCIAL_BIOSPECIMEN_VENDOR` vs `NONPROFIT_RESEARCH_CONSORTIUM`) | VERIFIED (entity-type correction: FIXED round 3) |

---

## E. Empirical claims — foundation-feature and MIL case study

| # | Claim | Number | Artifact | Status |
|---|---|---|---|---|
| E1 | Patient-grouped linear probes recover TSS from mean-pooled UNI2-h slide embeddings within each cohort: balanced accuracy 0.915 (LUAD, 15 sites, chance 0.067) and 0.901 (LUSC, 16 sites, chance 0.063) | as listed | `results/site_probe_summary.json` | VERIFIED |
| E2 | Patient-level permutation null is at chance (0.063 / 0.061) and both empirical upper-tail p-values are ≤ 0.0099 over 100 permutations | as listed | same | VERIFIED |
| E3 | The probe result is not an artefact of the ≥10-patient site threshold: 0.857/0.871 at ≥5 and 0.983/0.947 at ≥20 | as listed | `results/sensitivity_min5/…`, `results/sensitivity_min20/…` | VERIFIED — **the sensitivity runs used only 5 permutations (p ≤ 0.1667); the paper must say so** |
| E4 | **PARTIALLY SUPERSEDED (2026-09-06, R06/R07).** The point estimate (0.133/0.134) is confirmed by the corrected `inference_engine.fold_label_standardized_gap` on the same predictions, but the CI is not: the old `[0.078,0.189]`/`[0.081,0.190]` came from a patient-level bootstrap that does not preserve TSS-domain dependence across folds. The corrected, domain-cluster-bootstrap CI is materially wider: `[0.040,0.273]` (MIL-A) / `[0.028,0.253]` (MIL-B). | 0.1325 [0.040,0.273]; 0.1336 [0.028,0.253] | `results/revision_v3/inference_gap_recompute.csv` | SUPERSEDED (CI only; point estimate confirmed) |
| E5 | **SUPERSEDED (2026-09-06, R06).** These site-level permutation p-values used a DIFFERENT statistic than the reported gap/CI (E4), and in any case a null-simulation calibration check (4,000 synthetic null datasets with realistic domain dependence) found the corrected domain-cluster bootstrap's own tail-fraction is not validated as an exact test at nominal alpha=0.05 (empirical rate 0.066, +32% relative). No p-value of any kind is reported in the current manuscript for this outcome. | n/a | `results/revision_v3/null_calibration.json` | SUPERSEDED — do not cite a p-value for this gap |
| E6 | Adaptive ECE rises from 0.061→0.186 (M-HIER) and 0.067→0.191 (M-IER); Brier and NLL degrade correspondingly | as listed | same | VERIFIED |
| E7 | **PARTIALLY SUPERSEDED (2026-09-06, R06/R07 CI only).** Point estimates confirmed (0.000/0.008). Domain-cluster bootstrap CIs are wider and both now span zero: `[-0.004,0.007]` (MIL-A), `[-0.001,0.022]` (MIL-B). No p-value reported (see E5/E12). | 0.0002 [-0.004,0.007]; 0.0079 [-0.001,0.022] | `results/revision_v3/inference_gap_recompute_secondary.csv` | SUPERSEDED (CI only; point estimate confirmed) |
| E8 | Slide-weighted descriptive gaps were 0.099 and 0.109; these are retained as provenance only and are not the inferential result | as listed | `results/oof_site_effects.json`, `results/oof_seen_unseen_summary.csv` | VERIFIED — descriptive label required, not in the manuscript |
| E9 | Absolute patient-level accuracy: MIL-A 0.906 (seen 0.937 / unseen 0.811), MIL-B 0.897 (0.930 / 0.798) | as listed | `results/inference_supplement.json` → `models.*.accuracy` | VERIFIED — fixes review finding C2 |
| E10 | A patient-level TSS-only lookup reaches 0.883 ± 0.031 on lung, so the image models clear acquisition metadata by 2.3 and 1.5 accuracy points | 0.883 ± 0.031; +2.3 / +1.5 pts | `results/inference_supplement.json` → `patient_level_metadata_only_baseline`, `margin_over_metadata_only` | VERIFIED — margins recorded in the artifact, not hand-computed |
| E11 | **SUPERSEDED (2026-09-05/06, R02/R05).** `[0.464,0.964]`/`[0.463,0.963]` is the "pooled 5-fold descriptive fallback" bound, which understates uncertainty relative to the plan's preferred fixed-collection construction (each fold's own predictor bounded on its own test support). Corrected: `[0.338,0.965]` (MIL-A) / `[0.339,0.967]` (MIL-B). The TSS-only comparator is not an interval at all under the corrected theory (round 4: Corollary 1, formerly "Prop. 2"): it is exactly `0.500`. | see `results/revision_v3/predictor_bounds.csv` | `soict_siteconfound/bounds_engine.py`; `results/revision_v3/predictor_bounds.csv` | SUPERSEDED |
| E12 | **SUPERSEDED (2026-09-06, R06).** No Holm-adjusted p-value is reported anywhere in the current manuscript for any outcome (accuracy, Brier, NLL, or confidence): a null-simulation calibration check found the underlying bootstrap tail-fraction not validated as an exact test (see E5). `experiment_plan.md`'s multiplicity-correction commitment is honoured by NOT reporting an uncalibrated p as if it were a corrected one. | n/a | `results/revision_v3/null_calibration.json`; `results/revision_v3/inference_gap_recompute.csv` (holm column is null throughout) | SUPERSEDED — do not cite Holm-adjusted p-values |
| E13 | Confidence is saturated: mean 0.997 (MIL-A) and 0.995 (MIL-B), with 98.5% and 97.4% of patients above 0.99 | as listed | `results/inference_supplement.json` → `models.*.accuracy` | VERIFIED — fixes review finding M6 |
| E14 | Under that saturation adaptive ECE equals (mean confidence − accuracy) to four decimal places, so it restates the error rate; the manuscript therefore **omits ECE** and reports Brier and NLL | \|diff\| = 0.00000 in all four cells | `results/inference_supplement.json` → `models.*.adaptive_ece_diagnostic` | VERIFIED — fixes review finding C1 |
| E15 | Unseen sites are not merely smaller: median registry site size 25 (seen) vs 24 (unseen); means 32.9 vs 26.3 | as listed | `results/inference_supplement.json` → `models.*.site_size` | VERIFIED — closes review finding M11 |
| E16 | **SUPERSEDED (2026-09-05, R02).** The metadata-only lookup does NOT have an identified interval under the corrected theory: a TSS-only lookup is a site-only predictor (round 4: Corollary 1, formerly "Prop. 2"; `theory.md` v4), whose target-standardized accuracy under a label-uniform target is exactly $1/K=0.500$, not an interval. `[0.436, 0.936]` was computed by wrongly applying the generic `[0,1]`-fill-in envelope to a predictor whose structure is known. See `results/revision_v3/predictor_bounds.csv`. | 0.500 (exact) | `soict_siteconfound/bounds_engine.py::predictor_aware_accuracy_bounds` (PredictorType.SITE_ONLY); `results/revision_v3/predictor_bounds.csv` | SUPERSEDED — not re-verified as originally stated; do not cite the bracketed interval |
| E17 | **SUPERSEDED (2026-09-05, R02/R05).** "94.3%/94.6% interval overlap" is not a well-posed statistic once E16 is corrected (one side is an exact point, not an interval). The corrected, reportable claim: MIL-A/MIL-B/mean-logistic fixed-collection intervals ($[0.338,0.965]$ / $[0.339,0.967]$ / $[0.328,0.956]$, `results/revision_v3/predictor_bounds.csv`, `method=fixed_collection_...`) all **contain** the exact site-only value $0.500$ — this registry's D0 evidence does not distinguish these predictors from a trivial site-only rule under the declared uniform target, but it is a containment statement, not an overlap-fraction statement, and is now the manuscript's own wording (Sect. 8). | see `results/revision_v3/predictor_bounds.csv` | `soict_siteconfound/bounds_engine.py`; `results/revision_v3/predictor_bounds.csv`; `soict_siteconfound/manuscript/paper.tex` Sect. 8 | SUPERSEDED — replaced by the containment statement now in the manuscript; the 94%-overlap number must not be cited anywhere else in the paper (checked: 0 remaining occurrences in `manuscript/paper.tex` and `manuscript/tables/`) |
| E18 | 21 of the 68 observed cells hold fewer than five patients, so the lower bounds are noisier than the reported width suggests | 21/68 | `results/partial_identification.json` → `models.*.n_observed_cells_with_fewer_than_5_patients` | VERIFIED round 2 — was computed but unreported |
| E19 | The reported accuracies are **out-of-fold**, pooled over five folds, not a single held-out split | qualitative | Wording fixed in §7.2 | FIXED round 2 |
| E20 | **New (round 3).** The registry-level omega=0.500 (D-section, C10) and the fixed-collection OOF envelope width (0.628, E11) are explicitly distinguished in the manuscript as two different objects that happen to share units: omega is a model-free property of the full 946-patient registry at raw-TSS resolution; the OOF width additionally reflects that no individual fold-specific predictor sees anywhere near the full 68-site registry | 0.500 vs. 0.628 | `paper.tex` §6.2 ("two different objects that happen to share units") | FIXED — a reviewer required this distinction be made explicit rather than left for the reader to infer |
| E22 | **New (round 5).** Table 3's identified interval is a \emph{plug-in identified-region envelope}: it treats each observed cell's empirical accuracy as the population value, so it does not itself account for within-cell sampling error and carries no confidence-coverage guarantee. The prior wording ("so true intervals are at least this wide") asserted, without proof, that a finite-sample account would necessarily widen the interval — an unjustified direction claim, since sampling error could shift either endpoint either way. | qualitative (wording correction) | `manuscript/paper.tex` Table 3 caption + Sect. 7.2 prose | FIXED — removes an inferential overclaim about the relationship between the plug-in envelope and a hypothetical population/confidence interval |
| E21 | **New (round 4).** CABV is two separable stages, not one: an inner `cabv-2.0` metadata certificate (never reads pixels/features/model output, runs before training) and an outer `cabv-3.0` CLI envelope that always carries that certificate plus, only when `--predictions` is supplied, a second, model-dependent `prediction_evaluation` object reading a CSV of already-computed per-patient correctness. The prior manuscript draft named only `cabv-2.0` and stated CABV "never reads model outputs" as an unqualified, paper-wide claim — true only of the metadata stage, false of the (already-implemented, W3) prediction-evaluation stage. | schema versions verified directly against source | `identifiability_certificate.py::certify()` returns `"schema_version": "cabv-2.0"`; `cabv_cli.py`'s CLI `main()` wraps it as `"schema_version": "cabv-3.0"` with an optional `prediction_evaluation` key | FIXED — a real code/manuscript mismatch, not a wording nit; `paper.tex` §4 now describes both schemas and the stage split explicitly |
| RETIRED | Adaptive ECE rises 0.061→0.186 and 0.067→0.191, reported as independent corroboration | — | — | RETIRED 2026-09-05: degenerate under confidence saturation (E14) |

---

## F. Claims explicitly withheld

| # | Withheld claim | Reason |
|---|---|---|
| F1 | The audited MIL models causally use TSS | Only association measured; `oof_clustered_inference.json` cannot separate site from correlated biology |
| F2 | CABV establishes causal identifiability or clinical validity | Certificate always emits `CAUSAL-IDENTIFIABILITY-NOT-ASSESSED` |
| F3 | Results generalise to every pathology foundation model | Only UNI2-h features are available locally |
| F4 | PathoROB or DANTA constitutes external clinical validation of the audited MIL models | PathoROB validates the certificate; DANTA is the same TCGA population |
| F5 | WISP is an effective mitigation | Paired patient bootstrap on unseen TSS: +0.026, 95% CI [−0.013, 0.066] includes zero and it does not beat a matched-rank random projection (`results/site_subspace/summary.json`) — reported as a negative result only |
| F6 | The audited registries are representative of all TCGA subtype benchmarks | Two tasks audited locally; DANTA is a third protocol on the same population |
| F7 | "State of the art", "significantly better", "solves", "comprehensive" | Rule 14; no comparison table of competing methods exists in this paper |
| F8 | Any of the 47 Patho-Bench `JOINABLE_CANDIDATE_UNVERIFIED` tasks (D8) have a confirmed external provenance join | Candidate status only; CPTAC's own site-coding scheme was not located/verified this pass, PANDA/BRACS identifiers were checked by hand and carry no provenance signal at all |
| F9 | The domain-cluster bootstrap (Table 4) is a calibrated 95% confidence interval, or its tail fraction is a valid p-value | Null-simulation calibration check: empirical Type-I rate 0.066 vs. nominal 0.05 (+32%), interval coverage 0.933 vs. nominal 0.95 -- neither reached nominal in the checked configuration; reported as an exploratory percentile-bootstrap interval only |
| F10 | The generator's marginal associational null used to calibration-check the bootstrap (F9) represents a general causal null for the real seen/unseen effect | Stated explicitly in `theory.md`/`paper.tex`: this is a statement about one specific synthetic logistic model's zero coefficient on `group`, not a causal claim about the real data |

---

## G. Open reviewer objections to pre-empt in the text

| # | Objection | Where answered |
|---|---|---|
| G1 | "The full site×label target is an unreasonably demanding default." | §4 (CABV, "Inputs and the declared target"): default is a *diagnostic reference* target, declared and replaceable; §8 ("the default target is demanding by design") restates it. |
| G2 | "TSS is not a hospital/scanner." | §3 (Setting) and §8 ("TSS is a proxy"): TSS is registry metadata used as a source-domain proxy; §6.1's resolution audit (§6.1, "Raw codes are not institutions") gives the concrete Fox Chase/St. Joseph's evidence rather than leaving this a general caveat. |
| G3 | **Updated round 3.** "The unseen-site gap is confounded by class composition and fold, and the reported uncertainty is overstated." | §7.3: fold×class standardization, patient-equal weighting within stratum, and a domain-cluster bootstrap (not a site-level permutation, corrected from the pre-revision draft) whose own null-simulation calibration is reported and found short of nominal -- so the paper reports exploratory intervals and explicitly does NOT claim validated significance, rather than overstating confidence. |
| G4 | "Site decodability is already known." | §2 and §7.1: presented as a supporting replication, not the contribution, citing A1–A4. |
| G5 | "DANTA replication is a second cohort." | §6.2: explicitly the same TCGA population under a different released split. |
| G6 | **Updated round 3.** "Multiplicity across many reported quantities, or an inflated significance claim." | No Holm correction or p-value is reported anywhere in the current manuscript (§7.3): a null-simulation calibration check found the domain-cluster bootstrap's tail fraction and its own interval coverage both fall short of nominal, so all inference is reported as exploratory intervals with no significance claim at all, rather than a multiplicity-corrected one that could be second-guessed. |
| G7 | "Patho-Bench is being accused of confounding." | §6.3: readiness/disclosure finding only, now a 4-state breakdown (0 verified, 47 unverified candidates, 48 unresolved) rather than a bare 0/95. |
| G8 | **New (round 3).** "TSS-only lookup and the MIL classifiers were compared by an interval-overlap fraction, which is not a well-posed statistic once one side is an exact value." | §6.2/§7.2: TSS-only is Proposition 2's exact 1/K value, not an interval; the manuscript reports whether MIL-A/MIL-B's fixed-collection intervals *contain* that exact value, never an overlap fraction between two intervals. |
| G9 | **New (round 3).** "Why does a registry-level omega and a model's out-of-fold bound width both get called omega/interval width, if they measure different things?" | §7.2 states explicitly that the registry omega (0.500, a model-free property of the full registry) and the fixed-collection OOF envelope width (0.628, reflecting that no single fold's predictor sees the full registry) are two different objects that happen to share units. |

---

## H. Reproducibility / artifact claims (new, round 3, W7)

| # | Claim | Evidence | Status |
|---|---|---|---|
| H1 | External source fetches (Patho-Bench, PathoROB, DANTA-MIL) are pinned to the exact commit cited in the paper, with a post-checkout verification that fails loudly on mismatch, rather than cloning whatever `main` currently points to | `fetch_pathobench_readiness.sh`, `fetch_pathorob_metadata.sh`, `fetch_danta_splits.sh` (all three check `git rev-parse HEAD` against the pinned commit and `exit 1` on mismatch) | FIXED (R22) — not run end-to-end this pass (requires network access to those specific hosts at report time; the commit-checkout logic itself was not executed, only written and reviewed) |
| H2 | A staged pipeline runner replaces the flat `run_pipeline.sh` (which unconditionally re-ran every legacy, including R02-defective, script) with named stages and a smoke/full mode | `run_pipeline_v3.sh --mode smoke --stage all` | VERIFIED — actually executed this pass, exit code 0, <1 minute, touches no canonical data |
| H3 | The CLI produces a valid artifact end to end: registry CSV + predictions CSV -> `cabv_cli.py` subprocess -> JSON certificate with the expected top-level shape | `run_pipeline_v3.sh`'s `cli_e2e` stage | VERIFIED — actually executed this pass with a real subprocess call and JSON structure assertion, not just unit-tested |
| H4 | The full test suite passes | `python3 -m pytest soict_siteconfound/ -q` | VERIFIED — 86/86 passed at time of writing |
| H5 | **Updated (revision v5).** The compiled PDF's body plus Disclosure fits within 12 pages; the disclosure text is deliberately a user-pending placeholder | measured by pypdf page extraction and a rendered contact-sheet inspection, not `.tex` line count | `revision_v5/paper.pdf`, SHA-256 `237c191d63f11454b7eef8f526dfb485e411851dff912353cd1941b3e7f2803c`: Disclosure begins page 12; References begin page 13; no unresolved `??` references | VERIFIED for layout only. The authors must replace the placeholder with their actual competing-interest statement before submission; no statement is inferred. |
| H6 | **Updated (revision v4 round 3).** Full test suite passes 108/108 tests | `PYTHONPATH=. python3 -m pytest soict_siteconfound/ -q` | VERIFIED — 108 passed in 9.57s, including finite_reference_spec validation, extreme completions containment, and budgeted audit pool-exhaustion handling |

---

## I. Revision v4 Claims (E6, E7, E8) — Round 4 Verified (supersedes Round 3)

**Round 4 (2026-09-08).** A user-supplied counterexample showed `finite_reference_weights.py`
collapsed the sensitivity envelope to width 0 when a hidden slide's correctness was stored as
`NaN`, because `.groupby(...).agg(n_patches="count")` silently drops `NaN` rows from the count.
Fixed by separating "reference metadata" (IDs only) from "revealed outcomes" (correctness for
revealed items only) so hidden correctness cannot be read at all, and by sharing one
`compute_finite_reference_envelope()` between `finite_reference_weights.py` and
`confidence_set_engine.py` so the two engines cannot diverge (8 new regression tests). The fix was
wired into the real E6 mixed-subsampling call site and E8's `BudgetedAuditor`; a full clean
E6→E7→E8→tables→PDF chain was then re-run into a fresh `results/revision_v4_round4/` directory via
`run_pipeline_v3.sh --mode full --stage revision_v4` (E6/E8 previously hardcoded output paths and
`build_tables.py` silently fell back round3→hardcoded-literal→round2 on a missing artifact; E7 was
also found, during this pass, to be missing the `--output-dir` flag entirely — fixed). A lineage
manifest (`results/revision_v4_round4/lineage_manifest.json`) chains input→code→result→table→PDF
SHA-256 hashes plus `git_commit`. Two more bugs were found independent of the user's report:
`slide_provenance_manifest.csv` had `n_patches=0` for all 97 slides (I5, below); and
`ROUND_3_REVIEW_RESPONSE.md`'s own E8 table had wrong numbers for `uniform_cells` and every
patch-weighted column (confirmed to be a documentation error, not an engine bug, via a synthetic
10-vs-100-patch counter-test — I3, below). Full detail in `revision_v4/ROUND_4_REVIEW_RESPONSE.md`.

| # | Claim | Evidence | Status |
|---|---|---|---|
| I1 | **External Masked Evaluation (E6).** On PathoROB-Camelyon (22,402 patches, 97 slides, 5 centers, 91 derived grouping keys, zero partition leakage across keys), reference target accuracy under uniform $Q$ is 0.9111 (both slide-equal primary and patch-weighted sensitivity). Pooled accuracy overestimates ($0.9461$--$0.9936$). Restricted target drifts widely ($0.8451$--$0.9936$, drift $+0.0825$). Under mixed within-cell subsampling, unrevealed slides contribute finite-reference uncertainty via the round-4-fixed engine, yielding valid bound $[0.3218, 0.9984]$ (width $0.6767$), containing reference truth 0.9111 — matches the reviewer-supplied reference to 4 decimal places. CABV predictor-aware envelopes strictly contain 0.9111 across 100% of 28 masks. Site-only baseline frozen from train achieves exactly 0.5000 under uniform $Q$. | `soict_siteconfound/results/revision_v4_round4/external_masking_results.csv`, `external_predictions.parquet`, `revealed_items_manifest.csv`, `protocol_frozen.json`, Table 5 in paper | VERIFIED (E6 Round 4) — re-run into a fresh directory via `run_pipeline_v3.sh --mode full --stage revision_v4`, 12.26s, cached-feature reproduction (not fresh image→feature extraction), disclosed as such |
| I2 | **Finite-Sample Uncertainty Quantification (E7).** Evaluated across 6 simulation regimes (2,000 datasets each, 12,000 total). Point and region coverage are separated. CABV simultaneous Bonferroni Clopper-Pearson confidence sets achieve 100% point coverage (finite MC 95% CI $[0.9982, 1.0000]$) in 5 of 6 regimes: S1 width 0.5044, S2 width 0.2026, S3 width 0.5586, S4 width 0.6815 (region coverage 0.9985), S5 (extreme probabilities 0.02/0.98) width 0.2114; and point coverage 0.9930 (width 0.2758) under S6's clustered dependence stress ($\rho=0.30$). Plug-in point estimates are acknowledged as empirical sample estimators without coverage guarantees. **This module is a separate, stronger-assumption component and is NOT applied to the real 5-fold OOF ensemble in §7.2/§7.4** — see paper.tex §4 and the new §5 subsection "Finite-Sample Confidence Sets: A Calibration Check". | `soict_siteconfound/results/revision_v4_round4/e7_simulation_calibration.csv` (byte-identical to the round-3 artifact on unmodified rerun, confirming determinism; numbers previously stated in `CURRENT_STATUS.md` did NOT match this artifact and have been corrected) | VERIFIED (E7 Round 4) |
| I3 | **Budgeted Audit Efficiency (E8).** Separates empirical support completion from finite reference uncertainty via the round-4-fixed shared engine. Missing-cell-prioritized policy resolves missing support mass in 2.0 slides (mean AUWBC 0.0270 $\pm$ 0.0024); target-weighted resolves in 2.0 slides (AUWBC 0.0280 $\pm$ 0.0024); uniform_cells resolves in 2.1 slides (AUWBC 0.0275 $\pm$ 0.0034 — **round-3's own report table wrongly stated 0.0287; corrected**); uniform_groups resolves in 2.3 slides (AUWBC 0.0305 $\pm$ 0.0035). All four policies' primary/sensitivity columns are numerically identical for this dataset — verified via a synthetic 10-vs-100-patch counter-test that the engine DOES differentiate when slide sizes genuinely differ, so this is a real coincidence of the dataset's 2 initially-missing cells (uniform per-slide patch counts), not an engine bug. `protocol_frozen.json` is now written BEFORE the policy loop (captures `git_commit` and a UTC timestamp), with an explicit `retrospective_amendment_note` disclosing that round 3's equivalent file was written post-hoc. Pool exhaustion does not artificially inflate `actual_budget_spent`. | `soict_siteconfound/results/revision_v4_round4/acquisition_summary.csv`, `protocol_frozen.json` (numerically identical to round 3's committed file) | VERIFIED (E8 Round 4) — Round 2 claim of target-weighted superiority over missing-cell-prioritized remains SUPERSEDED/WITHHELD (0.0280 vs 0.0270); all 4 policies reported without an engineered "winner" |
| I4 | **Target Sensitivity & Restricted Targets (E8).** Distinguishes available-cell renormalization from domain-restricted targets. Truncating support over evaluation cells while missing required biological labels emits `EMPTY_TARGET` — never conflated with `NOT_DEFINED` (the distinct status the round-4-fixed finite-reference engine returns for a target-positive cell with zero reference items). `paper.tex` §7.4 now names both statuses explicitly and states why they differ. | `soict_siteconfound/results/revision_v4_round4/target_frontier.csv`, `test_budgeted_audit.py` | VERIFIED (E8 Round 4) |
| I5 | **New (Round 4).** `slide_provenance_manifest.csv`'s `n_patches` column was 0 for all 97 slides in round 3 (the split manifest carried no `n_patches` column, and `generate_provenance_manifest` silently defaulted every missing value to 0). Fixed: per-slide patch counts are now computed from the metadata and merged in; the function hard-raises on a missing/`NaN` column and asserts the summed `n_patches` equals the known total. | `soict_siteconfound/results/revision_v4_round4/slide_provenance_manifest.csv` (`n_patches` sums to 22402, matching total patches exactly; 0 slides at 0, was 97/97) | FIXED — a real code bug, found while implementing H4 |

### Additional Withheld Claims & Disclosures (Revision v4 Round 4)
- **F11:** Deterministic containment of CABV envelopes under whole-cell masking on a fixed reference sample is an arithmetic property of bounds, NOT claimed as statistical 95% confidence coverage.
- **F12:** Derived grouping keys on PathoROB-Camelyon (29 multi-node slides grouped to 23 verified biological patients, 68 individual slides without public patient identifiers) establish 91 unique cluster units. Zero partition leakage is verified across derived keys. Full biological patient leakage prevention across CAMELYON16 is NOT ASSESSED due to lack of primary source patient metadata.
- **F13:** ResNet-50 linear probe on Camelyon is explicitly an external method validation of CABV bounding under controlled missingness, NOT a benchmark of modern pathology foundation models.
- **F14:** Mixed subsampling containment is a valid finite-reference bound where unrevealed outcomes contribute $[0, 1]$ range; naive plug-in slide-mean collapse ($[0.7943, 0.9943]$, width $0.2000$) is SUPERSEDED as invalid.
