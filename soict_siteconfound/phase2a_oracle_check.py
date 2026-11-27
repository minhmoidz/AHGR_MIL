"""Phase-2A Layer-1 analytic oracle: definition and validation artifact.

Layer 1 of the Phase-2A protocol needs EXACT cell accuracies, not a large Monte
Carlo stand-in. For the generator in ``simulate_protocol_bias`` the features are
Gaussian conditional on (site, label) and the classifiers are linear, so the cell
accuracy is available in closed form.

Running this file writes ``results/phase2a/oracle_validation.json``: the evidence
that the closed form matches a Monte Carlo draw to within Monte Carlo noise, plus
the degenerate-case checks. The protocol cites the artifact, not a number quoted
in prose.

This script validates the oracle. It does NOT run the Phase-2A grid.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import sklearn
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from soict_siteconfound.simulate_protocol_bias import generate

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "phase2a_config.json"
OUT = ROOT / "results" / "phase2a" / "oracle_validation.json"

N_BIO = 4           # biological feature block
BIO_VARIANCE = 2.0  # biological + independent noise, each N(0, I_4)


def analytic_cell_accuracy(
    w: np.ndarray,
    b0: float,
    site: int,
    label: int,
    biology_strength: float,
    site_strength: float,
) -> float:
    """Exact accuracy of a linear classifier on cell (site, label).

    The decision statistic is

        z = w_bio . x_bio + w_site[site] * site_strength + b0,
        x_bio | (site, label) ~ N(biology_strength * (2*label - 1) * e1, 2 * I_4),

    so z is Gaussian with mean ``m`` and standard deviation
    ``sqrt(2) * ||w_bio||``.

    Tie convention: the prediction is 1 iff z > 0 and 0 when z <= 0, matching
    sklearn's binary ``predict``. With ``||w_bio|| > 0`` the event z == 0 has
    probability zero and the convention is immaterial; with ``||w_bio|| == 0``
    the statistic is deterministic and the convention decides the cell outright,
    so the degenerate branch is taken explicitly instead of dividing by zero.
    """
    w_bio, w_site = np.asarray(w[:N_BIO], dtype=float), np.asarray(w[N_BIO:], dtype=float)
    m = float(w_bio[0] * biology_strength * (2 * label - 1)
              + w_site[site] * site_strength + b0)
    sd = float(np.sqrt(BIO_VARIANCE) * np.linalg.norm(w_bio))

    if sd == 0.0:
        predicts_one = m > 0.0          # z <= 0 predicts class 0
        return float(predicts_one == bool(label))

    p_one = float(norm.cdf(m / sd))
    return p_one if label == 1 else 1.0 - p_one


def _fit(seed: int, rho: float, biology_strength: float, site_strength: float
         ) -> Tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    x, frame = generate(rng, 8, 100, rho, biology_strength, site_strength)
    clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000).fit(x, frame["label"])
    return clf.coef_[0], float(clf.intercept_[0])


def validate_against_monte_carlo(
    n_per_site: int = 25_000,
    seeds: Tuple[int, ...] = (7, 11, 23),
    rhos: Tuple[float, ...] = (0.0, 0.4, 0.8),
    biology_strength: float = 1.0,
    site_strength: float = 2.0,
) -> Dict[str, object]:
    """Compares the closed form against a Monte Carlo draw, per cell, on the z scale."""
    worst_abs, worst_z, n_cells = 0.0, 0.0, 0
    for seed in seeds:
        for rho in rhos:
            w, b0 = _fit(seed, rho, biology_strength, site_strength)
            rng = np.random.default_rng(10_000 + seed)
            x, frame = generate(rng, 8, n_per_site, 0.0, biology_strength,
                                site_strength, standardized=True)
            predicted = (x @ w + b0 > 0).astype(int)
            for site in range(8):
                for label in (0, 1):
                    mask = (frame["tss"] == f"site-{site}") & (frame["label"] == label)
                    n = int(mask.sum())
                    empirical = float((predicted[mask.to_numpy()] == label).mean())
                    exact = analytic_cell_accuracy(w, b0, site, label,
                                                   biology_strength, site_strength)
                    se = float(np.sqrt(max(exact * (1 - exact), 1e-12) / n))
                    worst_abs = max(worst_abs, abs(empirical - exact))
                    worst_z = max(worst_z, abs(empirical - exact) / se)
                    n_cells += 1
    return {
        "n_cells_checked": n_cells,
        "monte_carlo_per_cell": n_per_site,
        "max_abs_deviation": round(worst_abs, 6),
        "max_abs_z": round(worst_z, 3),
        "verdict": "within Monte Carlo noise" if worst_z < 4.0 else "MISMATCH",
    }


def validate_degenerate_cases() -> Dict[str, object]:
    """||w_bio|| = 0 and the exact-zero tie, checked against the linear rule itself."""
    checks = []
    w = np.zeros(16)
    w[N_BIO + 3] = 1.0                      # site 3 only; no biological weight
    for b0, site, label, expected in [
        (-0.5, 3, 1, 1.0),                  # m = 2.0 - 0.5 > 0  -> predicts 1
        (-0.5, 3, 0, 0.0),
        (-0.5, 0, 1, 0.0),                  # m = -0.5 <= 0      -> predicts 0
        (-0.5, 0, 0, 1.0),
        (0.0, 0, 0, 1.0),                   # m = 0 exactly -> predicts 0 (tie convention)
        (0.0, 0, 1, 0.0),
    ]:
        got = analytic_cell_accuracy(w, b0, site, label, 1.0, 2.0)
        checks.append({"b0": b0, "site": site, "label": label,
                       "expected": expected, "got": got, "ok": got == expected})
    return {"all_ok": all(c["ok"] for c in checks), "checks": checks}


def validate_constructed_gap(
    seeds: Tuple[int, ...] = tuple(range(9000, 9020)),
    rhos: Tuple[float, ...] = (0.0, 0.4, 0.8),
    biology_strength: float = 1.0,
    site_strength: float = 2.0,
    delta: float = 0.01,
) -> Dict[str, object]:
    """Checks that ``constructed_gap_pair`` really has a gap above the margin.

    B is A with its prediction inverted on the declared cell set F, so the true
    contrast is ``sum_{c in F} Q(c) * (2*acc_A(c) - 1)``. That is positive only
    while A is better than chance on F, which is not automatic: under strong
    confounding a site-exploiting fit can fall below chance on a minority-label
    cell. Because Q(F) = 4/16, clearing delta needs the mean accuracy of A on F to
    exceed 0.52, not merely 0.5. This is a FEASIBILITY check on the PROFILING
    seeds, disjoint from the analysis seeds; it is evidence that positive-margin
    cases exist, NOT a guarantee that every confirmatory seed clears delta.
    """
    cells_f = [(0, 0), (0, 1), (1, 0), (1, 1)]      # config: predictor_pairs[F]
    q = 1.0 / 16.0
    per_rho = {}
    for rho in rhos:
        gaps = []
        for seed in seeds:
            w, b0 = _fit(seed, rho, biology_strength, site_strength)
            gaps.append(sum(q * (2 * analytic_cell_accuracy(w, b0, s, y,
                                                            biology_strength, site_strength) - 1)
                            for s, y in cells_f))
        per_rho[str(rho)] = {"min": round(float(np.min(gaps)), 6),
                             "mean": round(float(np.mean(gaps)), 6),
                             "max": round(float(np.max(gaps)), 6)}
    worst = min(v["min"] for v in per_rho.values())
    return {
        "cell_set_F": [f"site-{s}_{y}" for s, y in cells_f],
        "seeds": "profiling seeds 9000..9019 (disjoint from the analysis seeds)",
        "delta": delta,
        "per_rho": per_rho,
        "min_gap_over_all_conditions": round(float(worst), 6),
        "exceeds_delta_on_these_profiling_seeds": bool(worst > delta),
        "status": ("feasibility evidence on the profiling seeds; NOT a guarantee for the "
                   "analysis seeds. The realised per-seed gap is reported in the confirmatory "
                   "run and comparisons are never filtered on it."),
        "margin_required_on_F": "mean accuracy of A on F above 0.52, since Q(F) = 0.25",
    }


def main() -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "artifact": "phase2a_oracle_validation",
        "purpose": "evidence that the Layer-1 analytic oracle is exact; the grid is NOT run here",
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "monte_carlo_validation": validate_against_monte_carlo(),
        "degenerate_cases": validate_degenerate_cases(),
        "constructed_gap_pair_feasibility": validate_constructed_gap(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["monte_carlo_validation"], indent=2))
    print("degenerate cases ok:", payload["degenerate_cases"]["all_ok"])
    print("constructed gap > delta on profiling seeds:",
          payload["constructed_gap_pair_feasibility"]["exceeds_delta_on_these_profiling_seeds"],
          "min", payload["constructed_gap_pair_feasibility"]["min_gap_over_all_conditions"])
    print("written:", OUT)
    return OUT


if __name__ == "__main__":
    main()
