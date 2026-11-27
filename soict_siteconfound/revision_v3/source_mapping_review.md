# W1 — TSS → source-name provenance audit (R04 gate)

Data source: official GDC TCGA Tissue Source Site code table
(https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tissue-source-site-codes), fetched
2026-09-05 via WebFetch, restricted to the 123 TSS codes actually present in
`results/{lung,kidney}_tss_support.csv` (cohorts TCGA-LUAD, TCGA-LUSC, TCGA-KICH, TCGA-KIRC,
TCGA-KIRP). Full row-level mapping: `results/revision_v3/source_mapping.csv`. Aggregate
before/after: `results/revision_v3/domain_resolution_audit.csv`. Unmatched-code report:
`results/revision_v3/domain_resolution_gaps.csv` (0 rows — every TSS code in the registry
resolved to a GDC Source Site string this session; see caveat below on trusting one fetch).

TSS is kept as a string throughout (`"05"` stays `"05"`, never coerced to numeric).

## 1. The plan's AK/AL example, confirmed and extended

The plan flagged that GDC lists TSS `AK` and `AL` under the same Source Site ("Fox Chase") with
different Study Names (Kidney renal clear cell carcinoma vs Kidney renal papillary cell
carcinoma), and that both appear in this registry. Confirmed. The audit also found this is not an
isolated pair:

- **"Fox Chase" / "Fox Chase Cancer Center" — 3 (D1-exact) or 4 (D2-alias) TSS codes, spanning
  BOTH tasks in this registry**: `64` (lung, LUAD), `AK` (kidney, KIRC), `AL` (kidney, KIRP) share
  the exact GDC string "Fox Chase"; `21` (lung, LUSC) is listed as "Fox Chase Cancer Center" — a
  documented abbreviation of the same name, not a fuzzy-text merge (see D2_ALIAS_GROUPS in
  `revision_v3/w1_domain_resolution_audit.py`'s companion mapping script; kept in a separate D2
  sensitivity layer, not folded into D1 by default).
- **"St. Joseph's Medical Center (MD)" — 4 TSS codes, also spanning both tasks**: `46` (lung,
  LUSC), `67` (lung, LUAD), `AS` (kidney, KIRC), `AT` (kidney, KIRP). `67` and `AS`/`AT` differ from
  `46` only by a hyphen-vs-space formatting artifact in the GDC table (`"-(MD)"` vs `" (MD)"`),
  treated as the same D1 name after whitespace/punctuation normalization only — no semantic
  merging was applied beyond fixing that formatting inconsistency.
- 35 more D1 groups span 2+ TSS codes each within a single task (e.g. University of Pittsburgh:
  `34`,`50` lung + `B0`,`B1` kidney; UNC: `38`,`51` lung + `B8`,`B9` kidney + `UW` kidney). Full
  list in the mapping-build script's printed grouping and in `source_mapping.csv`.

**This means single-label-per-raw-TSS-code (true in both registries, per `*_tss_support.csv`
purity=1.0 for every site) does NOT imply single-label-per-institution.** At source-name
resolution, several institutions supply patients to *both* classes of a task (via different TSS
codes) or to *both* tasks. This is exactly the R04 finding: raw TSS resolution cannot be read as
institution/domain independence without this mapping step.

## 2. New finding not explicit in the plan: 16/123 TSS codes (13%) are non-institutional aggregators, not hospitals

**Correction (post-review):** an earlier pass of this file lumped these 16 codes under one
"VENDOR_OR_CONSORTIUM" tag and described all of them in prose as "commercial ... vendors". That is
wrong for one of them. `source_mapping.csv`'s `entity_type` column now distinguishes:

- `COMMERCIAL_BIOSPECIMEN_VENDOR` (11 TSS codes): Indivumed, Cureline, ILSBio, Asterand — publicly
  documented for-profit biospecimen/tissue-bank companies.
- `NONPROFIT_RESEARCH_CONSORTIUM` (5 TSS codes): International Genomics Consortium (IGC) — a
  nonprofit research organization (est. 2003, Phoenix, AZ) that coordinated specimen acquisition
  for TCGA and other genomics projects. It is **not** a commercial vendor, even though it shares
  the audit-relevant property with the commercial vendors below (see next paragraph). Note this is
  a different "IGC" than the `bcr_center_type` column value `IGC`, which records the Biospecimen
  Core Resource that *processed* a specimen (a separate GDC field from Source Site) and is `IGC`
  for the large majority of rows regardless of Source Site — the two must not be conflated.

Both subtypes together cover 299/946 (31.6%) of lung patients and 107/894 (11.9%) of kidney
patients in this registry. **Grouping TSS codes by either kind of name does not establish, and may
actively obscure, physical-site identity** — a vendor or consortium name can aggregate tissue from
multiple true underlying collection points, so treating "same aggregator string" as "same
institution" would be a *new* mislabeling risk introduced by naive D1 grouping, not a fix to the
raw-TSS problem. The paper must state this explicitly, and must not describe the whole 16-code
group as "commercial" — only the 11 `COMMERCIAL_BIOSPECIMEN_VENDOR` codes are. This does not
invalidate the D1 collapse for the ~87% of patients with genuine hospital/university source names,
but it means D1's per-domain interpretation is heterogeneous and must be reported per entity type,
not uniformly as "institution" nor uniformly as "vendor".

## 3. Domain-resolution sensitivity result (D0 raw TSS vs D1 source name)

From `results/revision_v3/domain_resolution_audit.csv` (patient-level, uniform-over-observed-
domains×labels target, fold 0 registry — support tables are fold-invariant by construction):

| Task | Resolution | Domains | Target cells | Observed cells | Positivity coverage | omega (uniform target) |
|---|---|---:|---:|---:|---:|---:|
| Lung (LUAD/LUSC) | D0 raw TSS | 68 | 136 | 68 | 0.500 | 0.500 |
| Lung (LUAD/LUSC) | D1 source name | 41 | 82 | 68 | 0.829 | **0.171** |
| Kidney (KICH/KIRC/KIRP) | D0 raw TSS | 55 | 165 | 55 | 0.333 | 0.667 |
| Kidney (KICH/KIRC/KIRP) | D1 source name | 35 | 105 | 55 | 0.524 | **0.476** |

Reading this against the plan's own decision rule (Section 5, "Narrative chốt sau khi xem kết quả
W1"):

- Lung: omega drops from 0.500 (raw TSS) to 0.171 (source name) — a large, but not complete,
  reduction. Missing support at source-name resolution is still substantial (17% of uniform target
  mass), so the correct narrative is the plan's middle case: **domain-resolution dependence is
  itself a first-class result** ("đưa sự phụ thuộc vào định nghĩa provenance thành kết quả"), not
  "every institution has one label" (false — coverage is 83%, not 100%) and not "raw TSS failure is
  fully robust to proxy choice" (false — the gap shrinks by two-thirds).
- Kidney: omega drops from 0.667 to 0.476 — a smaller relative reduction (3-class positivity is
  harder to achieve at any resolution). The correct narrative here leans closer to the plan's first
  case: **missing support remains large even at source-name resolution**; the raw-TSS failure is
  not merely a naming artifact for the kidney task specifically.
- **Correction (post-review): the pushforward figure below was wrong in an earlier pass of this
  file and has been fixed.** That pass claimed `pushforward_omega_from_D0_uniform_target = 0.0` for
  both tasks "by construction," reasoning that every already-observed D0 cell trivially maps into
  an observed D1 cell. That reasoning only pushed forward the *observed* D0 cells, which indeed
  always lands on already-observed D1 cells — but it silently dropped every D0 cell that was
  *unobserved*, which is exactly the mass whose fate under coarsening is the actual question. Fixed
  in `bounds_engine.pushforward_target` (pushes the full D0 target grid, including zero-count
  cells, through the TSS→D1 map) plus `w1_domain_resolution_audit.pushforward_omega_d0_to_d1`, with
  two counterexamples in `test_bounds_engine.py` showing coarsening does not always collapse omega
  to 0 (two label-0-only domains merged stay label-1-empty) and does sometimes resolve it (a
  label-0-only and a label-1-only domain merged become fully observed). The corrected pushforward
  omega, computed by pushing target (a) — the **push-forward of the original D0 uniform target**,
  not a fresh target — through the actual TSS→D1 map and checking support against the D1-resolved
  registry, is:
  - Lung: **0.10294117647058824** (= 7/68)
  - Kidney: **0.37575757575757557**

  These are *smaller* than the freshly-defined D1-uniform omega (0.171 lung / 0.476 kidney) reported
  above, which makes sense: target (a) (push-forward of the D0 target) inherits the D0 target's
  original site-marginal weighting, while target (b) (a fresh uniform target defined directly at D1
  granularity) reweights every D1 domain equally regardless of how many raw TSS codes merged into
  it. The plan's Section 6.1 point stands, correctly stated: coarsening does resolve *some* real
  mass here (both pushforward numbers are well above 0 but well below the naive "reuse the D0
  positivity-coverage number" baseline of 0.500/0.667), and this is a genuine, non-tautological
  measurement of how much positivity failure is a resolution artifact versus how much survives
  coarsening — not an algebraic identity that was true regardless of the mapping.

## 3b. Seen/unseen lookup case study rerun at D1 (plan step 8, done)

**Correction (post-review): the table below originally reported only slide-level numbers,
inconsistent with this project's patient-level primary-metric convention
(`splits/canonical/TCGA-Lung/README.md` rule 3). Fixed in `w1_seen_unseen_d1_rerun.py` (now
computes and labels both units explicitly, deduplicating to one row per `patient_id` for the
patient rows rather than silently operating on `load_task`'s raw one-row-per-slide output).**

`results/revision_v3/seen_unseen_d0_vs_d1.csv` (per-fold; means below), using the same
train-majority-label lookup as `audit_metadata.py` but keyed on the D1 source name instead of raw
TSS, at both units:

| Task | Unit | Resolution | Mean accuracy | Mean seen-domain fraction |
|---|---|---|---:|---:|
| Lung | patient | D0 raw TSS | 0.883 | 0.754 |
| Lung | patient | D1 source name | 0.661 | 0.864 |
| Lung | slide | D0 raw TSS | 0.862 | 0.707 |
| Lung | slide | D1 source name | 0.641 | 0.811 |
| Kidney | patient | D0 raw TSS | 0.924 | 0.831 |
| Kidney | patient | D1 source name | 0.647 | 0.946 |
| Kidney | slide | D0 raw TSS | 0.925 | 0.831 |
| Kidney | slide | D1 source name | 0.651 | 0.945 |

The patient-level lung D0 figure (0.883) now matches the pooled TSS-only accuracy used elsewhere
in the manuscript (`manuscript/tables/tab_consequence.tex`), which was NOT true of the slide-level
0.862 previously reported here (and still separately present in the pre-existing, unmodified
`results/tss_only_fivefold.csv` / `manuscript/tables/tab_registry.tex`, which this pass did not
change — see the note in `revision_v3/STATUS.md` about that residual unit inconsistency elsewhere
in the legacy pipeline). **The qualitative finding is robust to this fix**: accuracy still drops
sharply from D0 to D1 at both units (patient: 0.883→0.661 lung, 0.924→0.647 kidney; slide:
0.862→0.641 lung, 0.925→0.651 kidney), even as the seen-domain fraction rises. This is a
genuinely new, non-obvious finding, not anticipated verbatim in the plan: coarsening to
source-name resolution simultaneously (a) raises the seen-domain fraction at test time (fewer,
larger domains means test sites are more often already present in training) **and** (b) sharply
*lowers* the majority-label lookup's accuracy, because several raw TSS codes that were previously
label-pure get merged under one source name whose training-set majority label is a worse predictor
of the mix now present. In other words, **the metadata-only shortcut's apparent strength is itself
resolution-dependent, not just the omega/support numbers** — an institution that submits both
LUAD-only and LUSC-only slides under different historical TSS codes looks like a strong site-label
shortcut at raw-TSS resolution and a much weaker one at source-name resolution. This directly
weakens any claim that a TSS-only or site-only baseline is a stable, resolution-independent
comparator against MIL models (relevant to R02).

## 4. What this does and does not license in the manuscript

- It licenses: reporting that the headline "single-label TSS ⇒ site-independent" framing is wrong
  as a general claim, with a quantified, resolution-dependent omega instead of a binary verdict.
- It licenses: identifying the specific AK/AL/64/21 and AS/AT/46/67 collisions (and the broader
  35-group list) as concrete, sourced counterexamples, not a generic limitations sentence.
- It does **not** license calling GDC "Source Site" strings physical hospital/lab/scanner
  identities without further evidence — some are (documented university medical centers), some are
  explicitly vendors. The paper must carry the entity-type distinction through, not flatten it.
- It does **not** license claiming the D1 seen/unseen case-study rerun (plan step 8) has been done
  — that is deferred; this session produced the mapping and the aggregate omega comparison only.

## 5. Confidence and residual risk

- The GDC table was fetched once this session via an automated HTML→markdown tool, not
  cross-checked against a second independent source or a downloaded raw file with its own hash.
  `revision_v3/issue_tracker.csv` R04 residual risk: re-verify a sample of rows (especially the
  AK/AL/AS/AT rows already checked here) against the GDC page rendered directly, or against the
  TCGA barcode/TSS reference table shipped with GDC's API, before the camera-ready if time allows.
  For this revision, the fetched table is treated as the best available evidence, consistent with
  the plan's citation.
- D2 alias judgment ("Fox Chase" ≈ "Fox Chase Cancer Center") is a documented-abbreviation call,
  not proven identity; kept as a separate sensitivity layer as the plan requires, not merged into
  the primary D1 result above (which only fixes whitespace/hyphen formatting, not name-length
  abbreviation).
- Not yet done (deferred to a later pass in this same session or a follow-up): rerunning the
  seen/unseen case study (plan step 8) at D1 resolution, and building the multi-panel D0/D1 figure
  named in the plan's W1 deliverables list.
