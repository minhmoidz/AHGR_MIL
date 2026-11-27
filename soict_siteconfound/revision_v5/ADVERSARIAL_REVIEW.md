# Adversarial review — CABV revision v5

Date: 2026-09-11. This is a repository-local review because no dedicated `review` skill is installed.

## Checks passed

- All 27 citation groups in `paper.tex` resolve to keys in `references.bib` (36 bibliography entries available).
- Final PDF has 15 pages total; body and Disclosure end on page 12, References start on page 12.
- PDF text contains no unresolved `??` references.
- Re-running `build_paper_tables_v5` in a fresh directory reproduces both manuscript table bodies byte-for-byte.
- Full test suite: 120 passed.

## Reviewer challenges and disposition

1. **Could the E8 result be mask cherry-picking?** No: all 427 predeclared masks are enumerated, with shared seeds and both targets/weightings. The rank-stability summary shows missing-cell prioritization first in all 16 aggregate conditions.
2. **Could the policy inspect hidden correctness?** The runner records metadata-only selection and joins revealed outcomes only for evaluation; this contract is tested by the v5 suite.
3. **Is Phikon a hidden retuning of the split?** No: checkpoint provenance, explicit IDs, fixed split, and train-only head are recorded. It is framed as representation sensitivity, not SOTA.
4. **Are masks or seeds independent cohorts?** No; this limitation is explicit in the paper and protocol.
5. **Does the external result establish clinical generalization?** No; fixed split and unassessed Camelyon16 biological patient identity are stated.
6. **Does Disclosure violate the page limit?** No; the verified PDF places Disclosure on page 12 and References on page 13.

## Remaining submission blockers

Only user-supplied author, affiliation, email, funding, and competing-interest metadata remain. W3 PathoROB-Tolkach ESCA remains deferred because its gates were not verified in the available time.
