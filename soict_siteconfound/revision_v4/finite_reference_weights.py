r"""Shared finite-reference weighting and bounding engine for E6 and E8 (Revision v4 Round 4).

Round-4 (H1) rewrite. The round-3 version computed reference counts (N_s, N_p) via
``correct_col.count()`` on a single ``df_reference`` table that carried real correctness for
every item, trusting a separate ``revealed_slide_ids`` set to gate which values were "allowed"
to be used. That design let a hidden item's correctness leak into the arithmetic through pandas'
NaN-skipping ``.count()``/``.sum()`` semantics: an item recorded as ``NaN`` (a legitimate way to
represent "the auditor has not been told this") silently vanished from the denominator instead of
being treated as a genuinely unrevealed [0, 1] item. Reproduced directly before this fix:

    cell 'a', two slides s1 (revealed, correct=1) and s2 (NOT revealed).
    correct(s2) = 0   -> sensitivity envelope [0.5, 1.0], width 0.5  (correct)
    correct(s2) = NaN -> sensitivity envelope [1.0, 1.0], width 0.0  (WRONG: claims certainty)

Fix: the auditor-facing function now takes two SEPARATE tables and can no longer see hidden
correctness at all, by construction, not by convention:

- ``reference_metadata``: one row per reference PATCH (cell, slide_id[, patch_id]), no
  correctness column. Defines N_s/N_p purely from item IDs, independent of what is revealed.
- ``revealed_outcomes``: one row per patch belonging to a REVEALED slide (slide_id[, patch_id],
  correct). Must exactly cover every patch of every revealed slide -- no more, no less; a missing
  or extra row is a validation error, not silently ignored.

Both estimands share the same validated arithmetic as ``confidence_set_engine.py`` via
``compute_finite_reference_envelope`` (H1 item 7: the two engines must never again disagree on
empty-cell handling).
"""

from typing import Dict, Optional, Set, Any
import numpy as np
import pandas as pd

try:
    from .confidence_set_engine import compute_finite_reference_envelope
except ImportError:  # pragma: no cover
    from confidence_set_engine import compute_finite_reference_envelope


def compute_finite_reference_bounds(
    reference_metadata: pd.DataFrame,
    revealed_outcomes: pd.DataFrame,
    target_q: Dict[Any, float],
    revealed_slide_ids: Set[str],
    cell_col: str = "cell",
    slide_id_col: str = "slide_id",
    patch_id_col: Optional[str] = "patch_id",
    correct_col: str = "correct",
) -> Dict[str, Any]:
    """Computes exact finite-reference bounds for both primary slide-equal and sensitivity
    patch-weighted targets, from metadata-only reference counts.

    Args:
        reference_metadata: one row per reference patch. Columns: cell_col, slide_id_col, and
            patch_id_col if given. MUST NOT contain a correctness column that this function
            reads -- if present it is ignored, since reference counts come only from row/ID
            presence here, never from a value column.
        revealed_outcomes: one row per patch belonging to a revealed slide. Columns:
            slide_id_col, patch_id_col (if given), correct_col. Must exactly cover every patch
            of every slide in `revealed_slide_ids` (validated below) and nothing else.
        target_q: Dict mapping cell -> target weight Q(c), summing to 1.0.
        revealed_slide_ids: Set of slide IDs whose outcomes are revealed to the auditor.
    """
    # 1. Validate target weights (unchanged from round 3).
    total_q = sum(target_q.values())
    if not np.isclose(total_q, 1.0, atol=1e-5):
        raise ValueError(f"target_q must sum to 1.0, got {total_q}")
    for c, w in target_q.items():
        if w < 0 or not np.isfinite(w):
            raise ValueError(f"target_q weight for {c} must be non-negative finite, got {w}")

    all_cells = sorted(target_q.keys(), key=lambda x: str(x))
    revealed_set = set(str(s) for s in revealed_slide_ids)

    ref_meta = reference_metadata.copy()
    ref_meta[slide_id_col] = ref_meta[slide_id_col].astype(str)
    ref_meta[cell_col] = ref_meta[cell_col].astype(str)

    # 2. Membership validation (H1 item 4): every revealed slide must actually be a reference item.
    reference_slide_set = set(ref_meta[slide_id_col].unique())
    unknown_revealed = revealed_set - reference_slide_set
    if unknown_revealed:
        raise ValueError(
            f"revealed_slide_ids contains slide IDs not present in reference_metadata: "
            f"{sorted(unknown_revealed)}"
        )

    # 3. Duplicate-item validation on the reference metadata itself.
    if patch_id_col is not None and patch_id_col in ref_meta.columns:
        item_key_cols = [slide_id_col, patch_id_col]
    else:
        # No patch-level ID given: each row of reference_metadata is itself one item.
        item_key_cols = None

    if item_key_cols is not None:
        dup_mask = ref_meta.duplicated(subset=item_key_cols, keep=False)
        if dup_mask.any():
            dupes = ref_meta.loc[dup_mask, item_key_cols].drop_duplicates()
            raise ValueError(
                f"reference_metadata contains duplicate (slide_id, patch_id) items: "
                f"{dupes.to_dict('records')}"
            )

    revealed_meta = ref_meta[ref_meta[slide_id_col].isin(revealed_set)].copy()

    rev_out = revealed_outcomes.copy()
    rev_out[slide_id_col] = rev_out[slide_id_col].astype(str)

    # 4. Validate revealed_outcomes: no duplicates, and exact coverage of revealed slides' items
    #    (H1 items 4-5: missing correctness for a declared-revealed item must raise, not be
    #    silently skipped or defaulted).
    if item_key_cols is not None and patch_id_col in rev_out.columns:
        dup_out = rev_out.duplicated(subset=item_key_cols, keep=False)
        if dup_out.any():
            dupes = rev_out.loc[dup_out, item_key_cols].drop_duplicates()
            raise ValueError(f"revealed_outcomes contains duplicate items: {dupes.to_dict('records')}")

        ref_keys = set(map(tuple, revealed_meta[item_key_cols].astype(str).to_numpy()))
        out_keys = set(map(tuple, rev_out[item_key_cols].astype(str).to_numpy()))
    else:
        if rev_out[slide_id_col].duplicated().any():
            raise ValueError("revealed_outcomes contains duplicate slide_id rows with no patch_id_col given")
        ref_keys = set(revealed_meta[slide_id_col])
        out_keys = set(rev_out[slide_id_col])

    missing_outcomes = ref_keys - out_keys
    if missing_outcomes:
        raise ValueError(
            f"revealed_outcomes is missing correctness for {len(missing_outcomes)} item(s) "
            f"belonging to a declared-revealed slide (first few: {sorted(missing_outcomes)[:5]}); "
            "a revealed slide must be fully covered, not silently partial"
        )
    extra_outcomes = out_keys - ref_keys
    if extra_outcomes:
        raise ValueError(
            f"revealed_outcomes contains {len(extra_outcomes)} item(s) not belonging to any "
            f"declared-revealed slide in reference_metadata (first few: {sorted(extra_outcomes)[:5]}); "
            "revealed_outcomes must exactly cover revealed_slide_ids' items, no more, no less"
        )

    # 5. Validate correctness values are in {0, 1} (accept bool/float-equal-to-0-or-1, reject NaN
    #    or anything else -- a NaN here is now structurally impossible to confuse with "unrevealed"
    #    since unrevealed items simply have no row in revealed_outcomes at all).
    bad_values = rev_out[~rev_out[correct_col].isin([0, 1]) & ~rev_out[correct_col].isin([0.0, 1.0])]
    if len(bad_values) > 0:
        raise ValueError(
            f"revealed_outcomes[{correct_col!r}] must be exactly 0 or 1 (no NaN, no other values); "
            f"found invalid values: {bad_values[correct_col].unique().tolist()[:5]}"
        )

    # 6. Per-cell metadata-only counts (reference_metadata alone, never revealed_outcomes/correctness).
    cell_total_slides: Dict[str, int] = ref_meta.groupby(cell_col)[slide_id_col].nunique().to_dict()
    cell_total_patches: Dict[str, int] = ref_meta.groupby(cell_col).size().to_dict()

    # 7. Per-cell revealed counts, from the validated, fully-covered revealed_outcomes table.
    rev_out_with_cell = rev_out.merge(
        ref_meta[[slide_id_col, cell_col] + ([patch_id_col] if item_key_cols is not None else [])].drop_duplicates(),
        on=([slide_id_col, patch_id_col] if item_key_cols is not None else slide_id_col),
        how="left",
    )
    if rev_out_with_cell[cell_col].isna().any():
        raise ValueError("internal join error: a revealed_outcomes row failed to match reference_metadata's cell")

    cell_rev_patches: Dict[str, int] = rev_out_with_cell.groupby(cell_col).size().to_dict()
    cell_rev_successes: Dict[str, int] = rev_out_with_cell.groupby(cell_col)[correct_col].sum().astype(int).to_dict()

    per_slide_mean = rev_out_with_cell.groupby([cell_col, slide_id_col])[correct_col].mean()
    cell_rev_slide_sums: Dict[str, float] = per_slide_mean.groupby(cell_col).sum().to_dict()
    cell_rev_slides: Dict[str, int] = rev_out_with_cell.groupby(cell_col)[slide_id_col].nunique().to_dict()

    reference_counts_slides = {c: int(cell_total_slides.get(c, 0)) for c in all_cells}
    revealed_counts_slides = {c: int(cell_rev_slides.get(c, 0)) for c in all_cells}
    revealed_slide_sums = {c: float(cell_rev_slide_sums.get(c, 0.0)) for c in all_cells}

    reference_counts_patches = {c: int(cell_total_patches.get(c, 0)) for c in all_cells}
    revealed_counts_patches = {c: int(cell_rev_patches.get(c, 0)) for c in all_cells}
    revealed_successes_patches = {c: int(cell_rev_successes.get(c, 0)) for c in all_cells}

    prim_envelope, prim_status = compute_finite_reference_envelope(
        target_weights=target_q,
        full_universe=all_cells,
        reference_counts=reference_counts_slides,
        revealed_counts=revealed_counts_slides,
        revealed_slide_sums=revealed_slide_sums,
        mode="slide_mean",
    )
    sens_envelope, sens_status = compute_finite_reference_envelope(
        target_weights=target_q,
        full_universe=all_cells,
        reference_counts=reference_counts_patches,
        revealed_counts=revealed_counts_patches,
        revealed_successes=revealed_successes_patches,
        mode="bernoulli",
    )

    cell_breakdown = {}
    for c in all_cells:
        cell_breakdown[str(c)] = {
            "N_slides": reference_counts_slides[c],
            "rev_slides": revealed_counts_slides[c],
            "N_patches": reference_counts_patches[c],
            "rev_patches": revealed_counts_patches[c],
        }

    missing_cell_mass = sum(
        target_q[c] for c in all_cells if reference_counts_patches[c] == 0 or revealed_counts_patches[c] == 0
    )

    def _as_result(envelope, status):
        if envelope is None:
            return {"lower": None, "upper": None, "width": None, "status": status}
        lower, upper = envelope
        return {"lower": lower, "upper": upper, "width": upper - lower, "status": status}

    return {
        "primary_slide_equal": _as_result(prim_envelope, prim_status),
        "sensitivity_patch_weighted": _as_result(sens_envelope, sens_status),
        "empirical_missing_cell_mass": float(missing_cell_mass),
        "cell_breakdown": cell_breakdown,
    }
