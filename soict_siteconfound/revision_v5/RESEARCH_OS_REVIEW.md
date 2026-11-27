# Research-OS-style review of CABV revision v5

Date: 2026-09-11. This review applies the repository's evidence-ledger discipline to CABV; it does not import legacy Candidate/GRACE evidence from `research_os/`.

## Claim gates

| Claim | Evidence | Decision |
|---|---|---|
| Site--label positivity can fail structurally and splitting cannot repair it | CABV theory proof, TCGA support audits | Keep as theory and registry-specific empirical claim |
| Missing-cell target risk is partially identified with sharp bounds under stated unrestricted-cell proviso | CABV finite-reference engine and proof artifacts | Keep, state proviso and target explicitly |
| Phikon tests representation sensitivity on the same frozen external split | `results/revision_v5/w2_phikon/final_verified/`, pinned revision/hash, explicit IDs | Keep as fixed-split representation evidence; no SOTA/clinical claim |
| E8 allocation is robust over the predeclared mask family | 427 masks, 2 targets, 2 weightings, 4 policies, 30 shared seeds; rank-stability summary | Keep as descriptive fixed-family robustness; masks/seeds are not cohorts |
| Target-weighted policy is superior | E8 paired comparisons | Reject: target-weighted is worse for 2/3/5-cell families |
| External ESCA task establishes generalization | No verified grouping/license/support gate | Deferred; no paper claim |

## Writing checks

- Abstract and contribution list now expose the exhaustive E8 and Phikon evidence.
- Table 5 reports encoder accuracy and E8 AUWBC together, with scope in the caption and prose.
- Disclosure remains on page 12 and references begin on page 13.
- Author, funding, and competing-interest fields remain user-pending.
- The paper does not use the legacy `research_os` Candidate/GRACE results as CABV evidence.

## Residual reviewer risks

The external split is fixed and Camelyon16 biological patient identity is unassessed. The 427 masks are an enumerated design family, not a population sample. Width is an estimand/support property and is not encoder-quality evidence. These limitations remain explicit in the manuscript and model/data cards.
