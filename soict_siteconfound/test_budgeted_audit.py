"""
Unit tests for E8 budgeted audit and target sensitivity (F1, F2, F8).
"""

import pytest
import pandas as pd
import numpy as np
from soict_siteconfound.revision_v4.budgeted_audit import (
    evaluate_target_sensitivity,
    BudgetedAuditor,
    compute_auwbc
)


def test_f8_counterexample_empty_target():
    # Counterexample from review:
    # Q uniform on (A, 0), (A, 1), (B, 0), (B, 1)
    # Observed: (A, 0) and (B, 1)
    # Neither domain A nor B supports both labels {0, 1}!
    target_q = {
        ("A", 0): 0.25,
        ("A", 1): 0.25,
        ("B", 0): 0.25,
        ("B", 1): 0.25,
    }
    obs_cells = [("A", 0), ("B", 1)]
    res = evaluate_target_sensitivity(target_q, obs_cells, required_labels=[0, 1])

    # Domain restricted balanced target MUST be EMPTY_TARGET
    assert res["status"] == "EMPTY_TARGET"
    assert res["retained_domains"] == []
    assert res["domain_restricted_balanced_q"] is None
    assert res["retained_domain_mass"] == 0.0

    # Available-cell renormalized target exists and has mass 0.5
    assert res["retained_cell_mass"] == 0.5
    assert np.isclose(res["available_cell_renormalized_q"][("A", 0)], 0.5)
    assert np.isclose(res["available_cell_renormalized_q"][("B", 1)], 0.5)


def test_valid_domain_restricted_target():
    target_q = {
        ("A", 0): 0.25,
        ("A", 1): 0.25,
        ("B", 0): 0.25,
        ("B", 1): 0.25,
    }
    # Domain A has both 0 and 1; Domain B only has 0
    obs_cells = [("A", 0), ("A", 1), ("B", 0)]
    res = evaluate_target_sensitivity(target_q, obs_cells, required_labels=[0, 1])

    assert res["status"] == "VALID_RESTRICTED_TARGET"
    assert res["retained_domains"] == ["A"]
    assert res["retained_domains_count"] == 1
    assert res["domain_restricted_balanced_q"] == {("A", 0): 0.5, ("A", 1): 0.5}


def test_f1_counterexample_revealing_one_slide_does_not_eliminate_cell_uncertainty():
    target_q = {("A", 0): 0.5, ("B", 1): 0.5}

    # Reference has 2 slides in cell ("A", 0), each with 50 patches (total 100)
    # and 2 slides in cell ("B", 1), each with 50 patches (total 100)
    slide_meta = pd.DataFrame([
        {"slide_id": "s_A1", "domain": "A", "label": 0} for _ in range(50)
    ] + [
        {"slide_id": "s_A2", "domain": "A", "label": 0} for _ in range(50)
    ] + [
        {"slide_id": "s_B1", "domain": "B", "label": 1} for _ in range(50)
    ] + [
        {"slide_id": "s_B2", "domain": "B", "label": 1} for _ in range(50)
    ])

    auditor = BudgetedAuditor(target_q=target_q, slide_metadata=slide_meta)

    # Acquire only slide s_A1
    df_h = auditor.run_policy("uniform_groups", max_budget=1, initial_revealed_slides=[], seed=42)

    # After 1 slide, empirical missing cell mass may drop if cell has 1 slide
    step1 = df_h.iloc[1]
    # Finite reference uncertainty width MUST NOT BE ZERO!
    # Because only 50/100 patches in that cell were revealed, and 0/100 in the other!
    assert step1["finite_reference_uncertainty_width"] > 0.0
    assert not step1["zero_uncertainty_achieved"]


def test_slide_with_multiple_cells_retains_both_cells():
    target_q = {("A", 0): 0.5, ("A", 1): 0.5}
    # Slide s_multi has 10 normal patches and 10 tumor patches
    slide_meta = pd.DataFrame([
        {"slide_id": "s_multi", "domain": "A", "label": 0} for _ in range(10)
    ] + [
        {"slide_id": "s_multi", "domain": "A", "label": 1} for _ in range(10)
    ])

    auditor = BudgetedAuditor(target_q=target_q, slide_metadata=slide_meta)
    cat = auditor.slide_catalog["s_multi"]
    assert ("A", 0) in cat["cells"]
    assert ("A", 1) in cat["cells"]
    assert cat["total_patches"] == 20


def test_pool_exhaustion_does_not_inflate_budget_spent():
    """G3 test: when slide pool is exhausted, actual_budget_spent stops incrementing."""
    target_q = {("A", 0): 0.5, ("B", 1): 0.5}
    # Exactly 2 slides in total
    slide_meta = pd.DataFrame([
        {"slide_id": "s1", "domain": "A", "label": 0},
        {"slide_id": "s2", "domain": "B", "label": 1}
    ])
    auditor = BudgetedAuditor(target_q=target_q, slide_metadata=slide_meta)
    # Run with max_budget = 5 (larger than total slides = 2)
    df_h = auditor.run_policy("uniform_groups", max_budget=5, initial_revealed_slides=[], seed=42)

    assert len(df_h) == 6  # steps 0, 1, 2, 3, 4, 5
    # step 2 acquires s2, budget_spent = 2.0
    assert df_h.loc[df_h["step"] == 2, "actual_budget_spent"].values[0] == 2.0
    # steps 3, 4, 5: pool exhausted, actual_budget_spent must stay 2.0
    assert df_h.loc[df_h["step"] == 5, "actual_budget_spent"].values[0] == 2.0
    assert bool(df_h.loc[df_h["step"] == 5, "pool_exhausted"].values[0]) is True
    # Primary uncertainty width is 0.0 at step 2
    assert df_h.loc[df_h["step"] == 2, "finite_reference_uncertainty_width"].values[0] == 0.0

