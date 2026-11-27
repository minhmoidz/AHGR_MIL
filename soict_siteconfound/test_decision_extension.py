"""Independent checks of finite-reference decisions and the width optimum."""
import itertools

import numpy as np

from soict_siteconfound.decision_extension import mass_greedy_order, paired_envelopes


def test_equal_cost_order_matches_exhaustive_subset_optimum():
    weights = np.array([.1, .3, .15, .15, .3])
    candidates = np.arange(5)
    for seed in [0, 17, 20260961]:
        order = mass_greedy_order(candidates, weights, seed)
        for budget in range(6):
            best = max(sum(weights[list(s)]) for s in itertools.combinations(candidates, budget))
            assert np.isclose(weights[order[:budget]].sum(), best)


def test_partial_reveal_can_certify_before_all_outcomes_are_known():
    weights = np.array([.6, .25, .15])
    contributions = np.array([.4, -.2, .1])
    lo, hi, mass = paired_envelopes(weights, contributions,
                                   np.array([[False, True, True]]),
                                   np.array([[-1, 1, 2]]))
    assert np.isclose(lo[0, 0], 0.)
    assert np.isclose(lo[0, 1], .05) and mass[0, 1] > 0
    assert np.isclose(lo[0, 2], .3) and np.isclose(hi[0, 2], .3)
    assert np.all(np.diff(lo) >= -1e-12) and np.all(np.diff(hi) <= 1e-12)


def test_outer_endpoints_cover_all_binary_extreme_completions():
    weights = np.array([.4, .35, .25])
    hidden = np.array([[False, True, True]])
    orders = np.array([[-1]])
    for signs in itertools.product([-1, 1], repeat=2):
        contribution = np.array([.2, .35*signs[0], .25*signs[1]])
        lo, hi, _ = paired_envelopes(weights, contribution, hidden, orders)
        assert lo[0, 0] <= contribution.sum()+1e-12
        assert hi[0, 0] >= contribution.sum()-1e-12
        # Changing hidden truth must not change the auditor's interval.
        assert np.isclose(lo[0, 0], -.4) and np.isclose(hi[0, 0], .8)


def test_no_reveal_after_exhaustion_leaves_the_bound_unchanged():
    lo, hi, mass = paired_envelopes(np.array([.3, .7]), np.array([-.1, .5]),
                                   np.array([[False, True]]), np.array([[-1, 1, -1]]))
    assert np.isclose(lo[0, 1], lo[0, 2])
    assert np.isclose(hi[0, 1], hi[0, 2])
    assert mass[0, 2] == 0
