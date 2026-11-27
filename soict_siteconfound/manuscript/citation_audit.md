# Citation audit — SOICT 2026 submission

Every entry in `references.bib` was verified against a primary bibliographic
record before it was cited (**2026-09-04**, with two entries added and one quote
verified **2026-09-05**). "Primary record" means one of:
Crossref DOI metadata (`api.crossref.org/works/<doi>`), the arXiv API
(`export.arxiv.org/api/query`), Europe PMC (`ebi.ac.uk/europepmc`), the PMLR or
NeurIPS official proceedings page, or the official repository / agency page for
an artifact.

No entry was written from memory. Author lists, titles, venues, volumes, pages
and years below were copied from the verified record, not reconstructed.
Where a record did not supply a field (e.g. page numbers), the field was
**omitted** rather than guessed.

Legend for **Type**: `primary` = the paper/record of record for the claim;
`artifact` = an official repository/dataset release, cited only to identify the
artifact and its commit.

---

## A. Verified entries

| Key | Claim it supports in `paper.tex` | Verified against | DOI / URL | Type | Status | Notes / limits |
|---|---|---|---|---|---|---|
| `howard2021site` | TCGA slides carry site-specific digital histology signatures affecting model accuracy and bias (§1, §2) | Crossref `10.1038/s41467-021-24698-1` — full author list, Nat Commun 12(1):4423, 2021 | https://doi.org/10.1038/s41467-021-24698-1 | primary | VERIFIED | Cited only for existence/impact of site signatures, not for our positivity claim. |
| `dehkharghanian2023biased` | Networks predict TCGA acquisition site without being trained to (§1, §2) | Crossref `10.1186/s13000-023-01355-3` + Europe PMC PMC10189924 (abstract read) | https://doi.org/10.1186/s13000-023-01355-3 | primary | VERIFIED | **Correction to project notes:** `README.md` and `literature_positioning.md` attribute PMC10189924 to "Schmitt et al."; the verified first author is **Dehkharghanian**. Reported numbers in that paper (DenseNet 70%, KimiaNet 86%) are not quoted in our text. |
| `komen2026pathorob` | PathoROB: medical-centre robustness benchmark for pathology foundation models; source of the curated control designs (§2, §6.3, Table 2) | Crossref `10.1038/s41467-026-73923-2` — Nat Commun 17(1):5218, 2026, 12 authors | https://doi.org/10.1038/s41467-026-73923-2 | primary | VERIFIED | Title verified as "Towards robust foundation models for digital pathology". The name *PathoROB* is verified from the project's official repository, not from the Crossref title. |
| `komen2024batch` | Foundation-model embeddings retain hospital signatures not removed by stain normalisation (§1, §2, §7.1) | arXiv API `2411.05489v1` — title, 4 authors, abstract, categories | https://arxiv.org/abs/2411.05489 | primary (preprint) | VERIFIED | Title is *"Do Histopathological Foundation Models Eliminate **Batch Effects**?"*. **The OpenReview id `Ty0ZlJOZQ0`** cited in `literature_positioning.md` as *"Do Histopathological Foundation Models Eliminate **Shortcut Learning**?" (2026)* could **not** be verified (OpenReview served a bot-challenge page). That unverified reference is therefore **not cited**; this arXiv paper is cited instead. |
| `huang2025flex` | FLEX: knowledge-guided adaptation improving cross-domain generalisation and fairness (§2) | Crossref `10.1038/s41467-025-66300-y` + Europe PMC abstract (PMID 41387953) confirming the method name "FLEX" | https://doi.org/10.1038/s41467-025-66300-y | primary | VERIFIED | **Correction to project notes:** `literature_positioning.md` describes this URL as combining "site-preserved validation … and external CPTAC/in-house evaluation". The verified abstract describes a task-specific information bottleneck validated on three cohorts (>9,900 slides). Our text therefore claims only "attacks the same problem from the mitigation side". |
| `zhang2025pathobench` | Patho-Bench standardises splits for 95 tasks across 33 public datasets (§2, §6.4) | arXiv API `2502.06750v1` — title, 5 authors, abstract | https://arxiv.org/abs/2502.06750 | primary (preprint) | VERIFIED | The "95 tasks / 33 datasets" figure used in §6.4 comes from **our own audit** of the released split files (`results/pathobench_readiness/summary.json`), not from the paper. |
| `pathobenchhf` | The exact released split files audited (§6.4) | Hugging Face dataset page; commit recorded in `results/pathobench_readiness/summary.json` | https://huggingface.co/datasets/MahmoodLab/Patho-Bench | artifact | VERIFIED | Cited only to pin the audited release (`60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387`). |
| `chen2024uni` | UNI, the general-purpose pathology foundation model whose released UNI2-h checkpoint produced our features (§7) | Crossref `10.1038/s41591-024-02857-3` — Nat Med 30(3):850–862, 2024, full author list | https://doi.org/10.1038/s41591-024-02857-3 | primary | VERIFIED | The paper describes UNI. **UNI2-h is a later released checkpoint and is not named in this paper**; the manuscript says "frozen UNI2-h features" and cites this paper for the model family only. |
| `geirhos2020shortcut` | Shortcut learning as a general deep-network failure mode (§1) | Crossref `10.1038/s42256-020-00257-z` — Nat Mach Intell 2(11):665–673, 2020 | https://doi.org/10.1038/s42256-020-00257-z | primary | VERIFIED | — |
| `zech2018variable` | Medical-imaging models generalise poorly across hospitals because of site-correlated signal (§1) | Crossref `10.1371/journal.pmed.1002683` — PLOS Med 15(11):e1002683, 2018 | https://doi.org/10.1371/journal.pmed.1002683 | primary | VERIFIED | Radiology, not pathology; cited as a cross-modality precedent only. |
| `kapoor2023leakage` | Leakage as a reproducibility failure across ML-based science (§2) | Crossref `10.1016/j.patter.2023.100804` — Patterns 4(9):100804, 2023 | https://doi.org/10.1016/j.patter.2023.100804 | primary | VERIFIED | — |
| `petersen2012positivity` | Positivity as a precondition; structural vs. random violations (§2, §3) | Crossref `10.1177/0962280210386207` — Stat Methods Med Res 21(1):31–54 | https://doi.org/10.1177/0962280210386207 | primary | VERIFIED | Crossref lists the online-first date 2010-10-28; the issue year is 2012. Bib entry uses 2012. |
| `damour2021overlap` | Overlap is harder to satisfy than intuition suggests (§2, §3) | Crossref `10.1016/j.jeconom.2019.10.014` — J Econometrics 221(2):644–654, 2021 | https://doi.org/10.1016/j.jeconom.2019.10.014 | primary | VERIFIED | An earlier guess at the DOI (`10.1016/j.jeconom.2020.12.002`) resolved to a **different** paper (Bai & Li, spatial panel models) and was discarded. |
| `pearl2014transportability` | Transporting an estimand needs assumptions beyond the observed distribution (§2, §3, Prop. 1 proof) | Crossref `10.1214/14-STS486` — Statist Sci 29(4), 2014 | https://doi.org/10.1214/14-STS486 | primary | VERIFIED | Crossref supplies **no page range** for this DOI; pages are therefore omitted from the bib entry rather than guessed. |
| `bareinboim2016fusion` | Same as above; data-fusion framing (§2, §3) | Crossref `10.1073/pnas.1510507113` — PNAS 113(27):7345–7352, 2016 | https://doi.org/10.1073/pnas.1510507113 | primary | VERIFIED | — |
| `barnard2026estimand` | Estimand selection under limited overlap involves a bias/estimand-mismatch trade-off (§1, §2) | Europe PMC (PMID 41669864) + Crossref `10.1093/biomtc/ujag014` — Biometrics 82(1):ujag014, 2026; abstract read in full | https://doi.org/10.1093/biomtc/ujag014 | primary | VERIFIED | First author is **Martha** Barnard (Crossref); an initial draft entry said "Mackenzie" and was corrected. |
| `ich2020estimands` | Declaring the target quantity before analysis is standard regulatory practice (§1) | Official EMA Step-5 guideline PDF (EMA/CHMP/ICH/436221/2017) | https://www.ema.europa.eu/en/documents/scientific-guideline/ich-e9-r1-addendum-estimands-and-sensitivity-analysis-clinical-trials-guideline-statistical-principles-clinical-trials-step-5_en.pdf | primary (guideline) | VERIFIED | Adopted Nov 2019, in effect 30 Jul 2020; bib year 2020. Cited as an analogy for pre-declaring an estimand, **not** as a claim that our setting is a clinical trial. |
| `leek2010batch` | Batch effects are a widespread confounder in high-throughput biology (§2) | Crossref `10.1038/nrg2825` — Nat Rev Genet 11(10):733–739, 2010 | https://doi.org/10.1038/nrg2825 | primary | VERIFIED | — |
| `cameron2015cluster` | Cluster-robust inference is required for grouped observations (§7.2) | Crossref `10.3368/jhr.50.2.317` — J Human Resources 50(2):317–372, 2015 | https://doi.org/10.3368/jhr.50.2.317 | primary | VERIFIED | Cited for the principle; our estimator is a stratified cluster bootstrap, which the paper discusses among cluster-robust methods. |
| `ilse2018abmil` | Attention-based MIL, the family the audited classifiers belong to (§7.2) | PMLR v80 page — title, authors, editors, pages 2127–2136, and the official BibTeX block | https://proceedings.mlr.press/v80/ilse18a.html | primary | VERIFIED | — |
| `lu2021clam` | (a) case-level splitting is the established convention (§1); (b) the verbatim generalization inference quoted in §1; (c) the attention-based MIL family (§7.2) | Crossref `10.1038/s41551-020-00682-w` — Nat Biomed Eng 5(6):555–570, 2021; methods and discussion read from PMC8711640 on 2026-09-05 | https://doi.org/10.1038/s41551-020-00682-w | primary | VERIFIED | Quoted text: *"datasets ... curated from multiple institutions (with source-specific variability) and a diverse patient distribution (for example, TCGA) are sufficient to develop ... models capable of generalization"*, and *"In the event that a single case has multiple slides, all of them are sampled together into the same set."* **CLAM also validates on two independent institutional cohorts (BWH); the manuscript says so explicitly and does not present CLAM as making an error.** |
| `shao2021transmil` | Transformer-based MIL (§7.2) | Official NeurIPS 2021 proceedings page — title, authors, proceedings volume | https://proceedings.neurips.cc/paper/2021/hash/10c272d06794d3e5785d5e7c5356e9ff-Abstract.html | primary | VERIFIED | The proceedings page shows **no page numbers**, so none are recorded. A secondary source claimed pp. 2136–2147; that was not used. |
| `guo2017calibration` | Calibration measurement (§7.2) | arXiv API `1706.04599v2` (title, authors, "ICML 2017" comment) | https://arxiv.org/abs/1706.04599 | primary | VERIFIED | Venue taken from the arXiv comment field; PMLR volume 70 is recorded without page numbers, which were not verified. |
| `nixon2019calibration` | Adaptive / equal-mass binning for calibration error (§7.2) | arXiv API `1904.01685v2` — title, 7 authors | https://arxiv.org/abs/1904.01685 | primary (preprint) | VERIFIED | No journal_ref in the arXiv record; cited as a preprint. |
| `weinstein2013tcga` | TCGA as the source of the audited registries (§1) | Crossref `10.1038/ng.2764` — Nat Genet 45(10):1113–1120, 2013 | https://doi.org/10.1038/ng.2764 | primary | VERIFIED | — |
| `grossman2016gdc` | The GDC, which distributes the barcodes carrying the TSS field (§1) | Crossref `10.1056/NEJMp1607591` — NEJM 375(12):1109–1112, 2016 | https://doi.org/10.1056/NEJMp1607591 | primary | VERIFIED | Cited for the data commons, not for the TSS field semantics, which we describe from the barcode itself. |
| `bejnordi2017camelyon` | CAMELYON, the primary source behind one PathoROB control design (§6.3) | Crossref `10.1001/jama.2017.14585` — JAMA 318(22), 2017 | https://doi.org/10.1001/jama.2017.14585 | primary | VERIFIED | Crossref gives the start page **2199** only; no end page is recorded, so none is claimed. Author list truncated after the CAMELYON16 Consortium entry, matching Crossref order. |
| `litjens2018camelyon` | The released CAMELYON dataset (§6.3) | Crossref `10.1093/gigascience/giy065` — GigaScience 7(6):giy065, 2018, full 17-author list | https://doi.org/10.1093/gigascience/giy065 | primary | VERIFIED | — |
| `tolkach2023esca` | The ESCA cohort behind one PathoROB control design (§6.3) | Crossref `10.1016/S2589-7500(23)00027-4` — Lancet Digit Health 5(5):e265–e275, 2023, full 16-author list | https://doi.org/10.1016/S2589-7500(23)00027-4 | primary | VERIFIED | A first draft of this entry had an author list written from memory (including a non-existent "Christoph Bucher") and was **replaced** with the Crossref list. |
| `pathorobrepo` | The exact PathoROB metadata release audited, with commit (§6.3, Table 2) | Official GitHub repository page | https://github.com/bifold-pathomics/PathoROB | artifact | VERIFIED | Commit `6583cf0b0d902c8cc032308262fa3a3befdc0687`; per-file SHA-256 hashes stored in `results/pathorob_cabv_validation.json`. |
| `dantarepo` | The independently released NSCLC folds audited (§6.2) | Official GitHub repository page | https://github.com/Kinajus/DANTA-MIL | artifact | VERIFIED | The repository states its manuscript is unpublished ("final bibliographic entry will be added after publication"), so **no paper is cited** — only the code/split release at commit `d3cf44df27937e6581c574337142f3e8e40a82f9`, with per-file SHA-256 in `results/danta_nsclc_cabv.json`. |

---

### A.2 Entries added 2026-09-05 (review response)

| Key | Claim it supports | Verified against | DOI / URL | Type | Status | Notes / limits |
|---|---|---|---|---|---|---|
| `manski2005partial` | When positivity fails the target is bounded rather than lost — the partial-identification framing behind Corollary 3 (§1, §2, §3.2) | Crossref `10.1016/j.ijar.2004.10.006` — Int J Approx Reason 39(2–3):151–165, 2005 | https://doi.org/10.1016/j.ijar.2004.10.006 | primary | VERIFIED | Cited for the *programme*, not for our specific corollary, which is elementary and proved in the paper. An earlier candidate (Manski, AER 1990) was dropped: no reliable DOI record could be retrieved. |
| `steyerberg2016validation` | Clinical prediction modelling answers the clustered-validation problem with internal–external validation (§2) | Crossref `10.1016/j.jclinepi.2015.04.005` — J Clin Epidemiol 69:245–247, 2016 | https://doi.org/10.1016/j.jclinepi.2015.04.005 | primary | VERIFIED | Full author list is Steyerberg & Harrell only (Crossref). Used to show the method exists and presupposes support, not to claim it solves our problem. |

---

## B. Candidates considered and rejected

| Candidate | Why it was not cited |
|---|---|
| OpenReview `Ty0ZlJOZQ0`, *"Do Histopathological Foundation Models Eliminate Shortcut Learning?"* (listed in `literature_positioning.md` as 2026) | OpenReview returned a bot-challenge page for both the forum URL and the API; title, authors, venue and year could not be verified against any primary record. Replaced by the verified `komen2024batch`. |
| "Schmitt et al., *Diagnostic Pathology* 2023" (as named in `README.md`) | The cited PMC record (PMC10189924) has **Dehkharghanian** as first author. Cited under the correct key `dehkharghanian2023biased`. |
| `10.1016/j.jeconom.2020.12.002` as the D'Amour overlap paper | Resolves to Bai & Li, *Dynamic spatial panel data models with common shocks*. Correct DOI located by Crossref title search. |
| A pages field for `pearl2014transportability` | Crossref returns no page range for this DOI; guessing "579–595" from memory would be fabrication. |
| Page numbers for `shao2021transmil` | Not shown on the official proceedings page. |
| A DANTA-MIL paper citation | No published record exists yet; the repository itself says so. |
| SOICT / Springer CCIS pages as references | Used only to determine submission format rules (12 pages excluding references, single-blind, LNCS/CCIS template); they support no scientific claim and are not in the bibliography. |
| Manski, *Nonparametric bounds on treatment effects*, AER 1990 | The canonical partial-identification citation, but no Crossref/JSTOR record could be retrieved to confirm volume/pages; replaced by the verifiable `manski2005partial`. |
| A named paper accused of over-reading a patient-disjoint split | We found no paper we could fairly single out: the works we checked either report external cohorts (CLAM) or make no domain-generalization claim. The manuscript therefore documents the *inference pattern* with a verbatim quote and notes the external-cohort backing, rather than naming an offender. |

---

## C. Claims deliberately left uncited

These statements in `paper.tex` are supported by **our own artifacts**, not by
literature, and are cross-referenced in `claim_evidence_matrix.md`:

- All registry counts, positivity coverages, normalized information values,
  metadata-only accuracies and seen-site fractions (§6.1) —
  `results/metadata_audit.json`, `results/identifiability_certificates.json`,
  `results/tss_only_fivefold.csv`.
- The simulation grid and its bias/coverage table (§5.2) —
  `results/simulation/headline.json`.
- The 12,000-replicate metadata stress result (§5.3) —
  `results/metadata_stress/stress_summary.csv`.
- The PathoROB, DANTA and Patho-Bench certificate rows (§6.2–§6.4, Table 2) —
  `results/pathorob_cabv_validation.json`, `results/danta_nsclc_cabv.json`,
  `results/pathobench_readiness/summary.json`.
- The UNI2-h probe and MIL seen/unseen results (§7) —
  `results/site_probe_summary.json`, `results/oof_clustered_inference.json`,
  `results/site_subspace/summary.json`.

Proposition 1, its proof and the two corollaries are self-contained; the
citations attached to them (`pearl2014transportability`,
`bareinboim2016fusion`, `petersen2012positivity`, `damour2021overlap`) mark the
statistical tradition the argument borrows from, and are **not** claimed to
state the proposition itself.

---

## C.2 Additional artifact-backed claims (added 2026-09-05)

- Identified-interval widths and per-model bounds (§1, §6.1, §7.2, Table 2,
  Table 3) — `results/partial_identification.json`.
- Absolute patient-level accuracies, the patient-level metadata-only baseline
  and the margins over it, Holm-adjusted p-values, confidence saturation, the
  adaptive-ECE degeneracy check and the seen/unseen site-size check (§7) —
  `results/inference_supplement.json`.

---

## D. Open items before submission

1. `TODO_BIBINFO_NEEDED` in `paper.tex`: real author names, ORCIDs,
   affiliations (SOICT 2026 is single-blind, so these must appear in the PDF),
   and a funding statement if required.
2. Re-verify `komen2026pathorob` page/article number at camera-ready time —
   Nature Communications article numbers are stable, but the record was read
   once, on 2026-09-04.
3. If OpenReview becomes reachable, re-check `Ty0ZlJOZQ0`; if it is a genuine
   distinct 2026 paper on shortcut learning in pathology foundation models, it
   belongs in §2 and may sharpen the novelty boundary.
4. `references.bib` now holds 33 entries, all cited; a ghost-entry check is part
   of the pre-submission script (`grep` of `\cite` keys against `@` keys).
