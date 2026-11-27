"""Guards for the Phase-2A Layer-1 analytic oracle.

The oracle replaces the Phase-1 practice of treating a large Monte Carlo draw as
exact truth, so it has to be right where Monte Carlo cannot check it: at the
degenerate boundary and at the tie convention. The Monte Carlo agreement itself
is checked here at small scale; the full-scale evidence is the artifact written
by ``phase2a_oracle_check.py``.

These tests run no Phase-2A condition.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from soict_siteconfound.phase2a_oracle_check import (
    analytic_cell_accuracy,
    validate_degenerate_cases,
)
from soict_siteconfound.simulate_protocol_bias import generate

BIO, SITE = 1.0, 2.0


def test_degenerate_zero_biological_weight_does_not_divide_by_zero():
    """||w_bio|| = 0 makes the score deterministic; the accuracy is 0 or 1."""
    report = validate_degenerate_cases()
    assert report["all_ok"] is True
    for check in report["checks"]:
        assert check["got"] in (0.0, 1.0)


def test_tie_at_exactly_zero_predicts_class_zero_like_sklearn():
    """An exact zero score predicts class 0 in sklearn's binary predict; the
    oracle must use the same convention or the degenerate cells flip."""
    w = np.zeros(16)                      # every score is exactly b0 = 0
    assert analytic_cell_accuracy(w, 0.0, site=0, label=0, biology_strength=BIO,
                                  site_strength=SITE) == 1.0
    assert analytic_cell_accuracy(w, 0.0, site=0, label=1, biology_strength=BIO,
                                  site_strength=SITE) == 0.0
    x = np.zeros((4, 16))
    clf = LogisticRegression().fit(np.vstack([x, x + 1]), [0, 0, 0, 0, 1, 1, 1, 1])
    clf.coef_[:] = 0.0
    clf.intercept_[:] = 0.0
    assert clf.predict(x).tolist() == [0, 0, 0, 0]


def test_analytic_accuracy_is_a_probability_and_moves_the_right_way():
    w = np.zeros(16)
    w[0], w[4] = 1.0, 0.5                 # biological weight on e1, site-0 weight
    for label in (0, 1):
        value = analytic_cell_accuracy(w, 0.0, 0, label, BIO, SITE)
        assert 0.0 <= value <= 1.0
    # A stronger biological signal cannot hurt a classifier that uses it.
    weak = analytic_cell_accuracy(w, 0.0, 0, 1, biology_strength=0.1, site_strength=SITE)
    strong = analytic_cell_accuracy(w, 0.0, 0, 1, biology_strength=3.0, site_strength=SITE)
    assert strong > weak


@pytest.mark.parametrize("rho", [0.0, 0.8])
def test_small_scale_monte_carlo_agreement(rho):
    """Cheap in-suite version of the artifact check: 8000 patches per cell."""
    rng = np.random.default_rng(3)
    x, frame = generate(rng, 8, 100, rho, BIO, SITE)
    clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000).fit(x, frame["label"])
    w, b0 = clf.coef_[0], float(clf.intercept_[0])

    rng = np.random.default_rng(4)
    mc_x, mc = generate(rng, 8, 8_000, 0.0, BIO, SITE, standardized=True)
    predicted = clf.predict(mc_x)
    for site in range(8):
        for label in (0, 1):
            mask = ((mc["tss"] == f"site-{site}") & (mc["label"] == label)).to_numpy()
            empirical = float((predicted[mask] == label).mean())
            exact = analytic_cell_accuracy(w, b0, site, label, BIO, SITE)
            se = np.sqrt(max(exact * (1 - exact), 1e-12) / mask.sum())
            assert abs(empirical - exact) < 5 * se + 1e-3
