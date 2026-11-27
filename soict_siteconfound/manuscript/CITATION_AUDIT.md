# Final citation audit

## Mechanical checks

- Bibliography style: `splncs04`.
- Entries in `references.bib`: **31**.
- Distinct citation keys used by the compiled manuscript: **31**.
- Undefined citation keys: **0**.
- Uncited bibliography entries: **0**.
- Compiled `paper.bbl` entries: **31**, alphabetically ordered by author under
  the Springer style.
- Matches for `[?]`, `??`, `TODO`, `FIXME`, `TBD`, `citation needed`, or
  `undefined reference` in final TeX/BibTeX sources and `paper.bbl`: **0**.

The key-set comparison was performed on `abstract_revised.tex`,
`body_final.tex`, `theory_final.tex`, and `references.bib`, rather than inferred
from visible citation numbers.

## Claim-to-source audit

| Claim family | Keys checked | Outcome |
|---|---|---|
| Positivity and overlap | `damour2021overlap`, `petersen2012positivity` | The cited works support overlap/positivity as conditions on what observational comparisons can support. No claim that these diagnostics produce CABV's pairwise decision is attributed to them. |
| Partial identification | `imbensmanski2004`, `manski2005partial`, `polo2024weak` | Supports bounding under incomplete identification and the weak-supervision example. The paper explicitly disclaims new partial-identification theory. |
| Transportability and data fusion | `pearl2014transportability`, `bareinboim2016fusion` | Supports the statement that transportability requires assumptions relating populations. CABV is not described as a transport estimator. |
| Partial transportability | `jalaldoust2024partial` | Nearby text accurately limits the comparison to structural/causal assumptions used to bound classifier performance in unseen domains. No superiority claim is made. |
| ODD | `mishra2025odd` | Nearby text describes overlap-aware disagreement and domain classifiers for target-performance estimation. CABV's discrete target-support decision is distinguished without calling it superior. |
| PathoROB | `komen2026pathorob` | Supports controlled site-label-correlation designs and identifies the audited project family. Numerical CABV results come from local artifacts, not from the citation. |
| FLEX | `huang2025flex` | Used only to identify a foundation-model adaptation approach; no empirical comparison with CABV is claimed. |
| Patho-Bench | `zhang2025pathobench`, `pathobenchhf` | Paper and official dataset release identify the benchmark; the 95-task/33-dataset metadata audit is attributed to the project's own readiness artifacts. |
| UNI and UNI2-h | `chen2024uni`, `mahmoodlab2025uni2h` | The paper cites the original UNI study and the official UNI2-h model card separately, without treating the card as a peer-reviewed UNI2-h paper. |
| ABMIL | `ilse2018abmil` | Supports identification of Gated Attention MIL. The reported bounds are locally artifact-derived. |
| Phikon | `filiot2023phikon` | Supports model identification; the fixed-reference result is locally artifact-derived. |
| TCGA/GDC | `weinstein2013tcga`, `grossman2016gdc` | Supports the TCGA/GDC source context. The manuscript correctly calls raw TSS administrative identifiers rather than verified physical sites. |
| DANTA-MIL | `dantarepo` | Official repository identifies the matched split. The manuscript explicitly says this reuses the TCGA registry and is not an independent cohort replication. |
| Site effects and shortcuts | `howard2021site`, `dehkharghanian2023biased`, `komen2024batch`, `geirhos2020shortcut`, `zech2018variable` | Supports detectable acquisition-site signatures and shortcut-risk motivation. The manuscript reports association, not causal shortcut use. |
| Patient splitting and pathology MIL | `kapoor2023leakage`, `lu2021clam`, `shao2021transmil` | Supports leakage/splitting context and established MIL evaluation practice. The manuscript does not claim patient-disjoint evaluation is useless. |
| Domain generalization surveys and validation | `jahanifar2025domain`, `zamanitajeddin2024benchmarking`, `steyerberg2016validation` | Supports adjacent domain-generalization and internal-external-validation context; these are not presented as equivalent to CABV. |

## Bibliographic metadata

The detailed primary-record audit is retained in `citation_audit.md`. It records
DOI/Crossref, official proceedings, arXiv, Europe PMC, agency, model-card, or
official repository verification for every entry. Specific earlier metadata
hazards were already corrected: TransMIL pages, Pearl--Bareinboim pages, the
TCGA corporate author, the ABMIL proceedings entry, and the attribution of the
TCGA site-prediction paper. An unverified OpenReview candidate was not cited.

## Verdict

- Citation-to-claim mismatches: **0 found**.
- Stale numbering: **0**; numbering is generated from `splncs04`.
- Bibliography format valid: **YES**.

**Citation verdict: PASS.**
