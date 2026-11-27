# Constrained Envelope QA

## Scope

This audit covers only the cell-wise constrained CABV envelope inserted after
the sharpness corollary. Theorem 1, experimental results, tables, and numerical
claims were not changed.

## Assumption audit

- **Validity for every completion:** The proposition requires
  \(\ell_c\le d_c(K)\le u_c\) for every valid common completion
  \(K\in\mathcal C\) and every unsupported cell \(c\notin\mathcal O\).
  These bounds are not inferred from observed-support reweighting.
- **Admissible range:** The statement requires
  \(-1\le\ell_c\le u_c\le1\), consistent with
  \(d_c(K)\in[-1,1]\).
- **Nonnegative weights:** Multiplication preserves each inequality because
  \(Q(c)\ge0\).
- **Aggregation:** Summing over unsupported cells and adding
  \(\Delta_{\mathcal O}\) gives exactly the stated endpoints.
- **Generic recovery:** Setting \(\ell_c=-1\) and \(u_c=1\) in every
  unsupported cell gives
  \([\Delta_{\mathcal O}-\omega,\Delta_{\mathcal O}+\omega]\), since
  \(\omega=\sum_{c\notin\mathcal O}Q(c)\).
- **No silent extrapolation:** Tighter constraints must be externally
  justified, stated, and defended. The result makes no domain-adaptation,
  causal-transport, imputation, or learned-extrapolation claim.
- **Site-only relation:** Corollary 1 is described only as illustrating the
  principle that known predictor structure can provide information beyond the
  generic envelope. It is not asserted to be an arbitrary
  \(\ell_c/u_c\) construction.

## Verdict

**PASS.** The constrained envelope follows by monotonic weighted summation,
recovers generic CABV exactly at \([-1,1]\), and introduces no assumption
from observed data alone.

## Build and layout audit

- `tectonic paper.tex` completed and produced `paper.pdf`.
- The PDF contains no overfull-box warning.
- All four checks in `test_paper_pdf_compliance.py` and
  `test_revision_v5_paper_tables.py` passed.
- Main content, including the disclosure, ends on page 12; references begin
  at the top of page 13.
- Theorem 1, experimental procedures, table entries, and numerical values are
  unchanged; only surrounding prose was compressed for the page budget.
