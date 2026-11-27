"""Phase-2A: the frozen grid, executed exactly as pre-registered in v2.2.

This module contains the mechanics only -- the data-generating process, the
predictors, the masks, the decision rules and the metrics. Every design choice it
implements is fixed in ``phase2a_config.json`` (sha256 checked at import of the
runner), and the interpretation of whatever comes out is fixed in
``PHASE2A_PROTOCOL.md`` section 7. Nothing here selects a condition, a threshold
or a metric.

Two conventions are technical rather than pre-registered, and are declared here
so they are visible rather than buried:

* ``sign_error`` is ``decision * Delta_true < 0``; the remaining margin
  violations (correct direction, or ``Delta_true`` exactly 0) fall into
  ``right_sign_insufficient_margin``. The two sub-rates therefore partition the
  violations, which is what the config asks for. Only ``identical`` produces
  ``Delta_true == 0`` exactly.
* Stress masks are built from the TRUE (Layer-1 analytic) cell contrasts in both
  layers, so a mask is a fixed design object for a given (seed, rho, pair) and the
  two layers differ only in the estimate that is fed to the rules.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

from soict_siteconfound.phase2a_oracle_check import analytic_cell_accuracy
from soict_siteconfound.simulate_protocol_bias import generate

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "phase2a_config.json"
FROZEN_CONFIG_SHA256 = "dcd6f1e28b56a554fad4aa8d1951094b39756c2237627b32bfc2f31337cd0f8a"

N_SITES = 8
CELLS: Tuple[Tuple[int, int], ...] = tuple((s, y) for s in range(N_SITES) for y in (0, 1))
N_CELLS = len(CELLS)
Q = np.full(N_CELLS, 1.0 / N_CELLS)              # primary target, fixed before masking
F_CELLS = tuple(i for i, (s, _) in enumerate(CELLS) if s in (0, 1))   # constructed pair
ENTROPY = 20260913
STREAM = {"training": 0, "training_resample": 1, "evaluation": 2, "masks": 3, "bootstrap": 4}
N_BIO = 4
BIO_SD = np.sqrt(2.0)
BIOLOGY_STRENGTH = 1.0
SITE_STRENGTH = 2.0
N_PER_SITE_TRAIN = 100
DELTA = 0.01
# Both decision rules use strict inequality, so an estimate sitting exactly ON the
# threshold abstains. The envelope form (obs_sum vs delta+omega) and the standardized
# form (obs_sum/(1-omega) vs t_omega) are the same comparison in exact arithmetic but
# can land on opposite sides of a tie by one ulp in IEEE double; the profiling run of
# 2026-09-13 hit 30 such ties. TIE_TOL makes "strict" mean strict for both forms. It is
# eight orders of magnitude below the coarsest achievable estimate spacing (1/(16*400)
# = 1.5625e-4 at the largest n_per_cell), so it can only ever fire on an exact tie.
TIE_TOL = 1e-12
PAIR_IDS = ("identical", "refit_pair", "bio_vs_site", "regularization_pair",
            "constructed_gap_pair")
HETEROGENEOUS_PAIRS = ("bio_vs_site", "refit_pair", "constructed_gap_pair")
ABSTENTION_COSTS = (0.0, 0.5, 1.0)
HEADLINE_COST = 0.5
T_GRID = tuple(round(0.01 * i, 2) for i in range(51))     # 0.00 .. 0.50


def load_config(check_hash: bool = True) -> dict:
    if check_hash:
        digest = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
        if digest != FROZEN_CONFIG_SHA256:
            raise RuntimeError(
                f"phase2a_config.json hash {digest} != frozen {FROZEN_CONFIG_SHA256}. "
                "The run must execute the frozen design, not a drifted copy."
            )
    return json.loads(CONFIG_PATH.read_text())


def rng_for(stream: str, seed: int, rho_index: int) -> np.random.Generator:
    """Independent stream per role, per seed, per rho."""
    return np.random.default_rng(
        np.random.SeedSequence(entropy=ENTROPY, spawn_key=(STREAM[stream], seed, rho_index))
    )


def observational_weights(rho: float) -> np.ndarray:
    """P_obs(s, y) = (1/8) * p_{s,y}, p(y=1|s) = (1+rho)/2 for odd s, else (1-rho)/2."""
    w = np.empty(N_CELLS)
    for i, (s, y) in enumerate(CELLS):
        p1 = (1.0 + rho) / 2.0 if s % 2 == 1 else (1.0 - rho) / 2.0
        w[i] = (1.0 / N_SITES) * (p1 if y == 1 else 1.0 - p1)
    return w


# --------------------------------------------------------------------------- #
# data and predictors
# --------------------------------------------------------------------------- #
def _sample_cell(rng: np.random.Generator, site: int, label: int, n: int) -> np.ndarray:
    """Draw n examples from the generator's law for one (site, label) cell.

    ``generate`` cannot produce a balanced design, so Layer 2 samples cells
    directly. The law is the generator's own: biological signal N(mu, I) plus
    independent noise N(0, I) is N(mu, 2I), and the site block is the same
    deterministic one-hot of height ``site_strength``.
    """
    x_bio = rng.normal(scale=BIO_SD, size=(n, N_BIO))
    x_bio[:, 0] += BIOLOGY_STRENGTH * (2 * label - 1)
    x_site = np.zeros((n, 12))
    x_site[:, site] = SITE_STRENGTH
    return np.concatenate([x_bio, x_site], axis=1)


def _training_sample(rng: np.random.Generator, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    """The observational training sample, from the generator pinned in the config."""
    x, frame = generate(rng, N_SITES, N_PER_SITE_TRAIN, rho,
                        BIOLOGY_STRENGTH, SITE_STRENGTH)
    return x, frame["label"].to_numpy()


def _fit(x: np.ndarray, y: np.ndarray, c: float = 1.0) -> Tuple[np.ndarray, float]:
    clf = LogisticRegression(solver="lbfgs", C=c, max_iter=2000,
                             fit_intercept=True, penalty="l2")
    clf.fit(x, y)
    return clf.coef_[0].astype(float), float(clf.intercept_[0])


@dataclass(frozen=True)
class LinearModel:
    w: np.ndarray
    b0: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.w + self.b0 > 0.0).astype(int)

    def cell_accuracies(self) -> np.ndarray:
        return np.array([analytic_cell_accuracy(self.w, self.b0, s, y,
                                                BIOLOGY_STRENGTH, SITE_STRENGTH)
                         for s, y in CELLS])


@dataclass(frozen=True)
class InvertedOnCells:
    """A with its prediction inverted wherever the site is in the declared block.

    F holds both labels at sites 0 and 1, so this is a function of (x, site): no
    true label is read at prediction time.
    """
    base: LinearModel
    sites: Tuple[int, ...]

    def predict_cell(self, x: np.ndarray, site: int) -> np.ndarray:
        p = self.base.predict(x)
        return 1 - p if site in self.sites else p

    def cell_accuracies(self) -> np.ndarray:
        acc = self.base.cell_accuracies().copy()
        idx = np.array(F_CELLS)
        acc[idx] = 1.0 - acc[idx]
        return acc


def fit_predictors(seed: int, rho: float, rho_index: int) -> Dict[str, object]:
    """The four fits plus the constructed partner, for one (seed, rho)."""
    rng_train = rng_for("training", seed, rho_index)
    x, y = _training_sample(rng_train, rho)

    a = LinearModel(*_fit(x, y, c=1.0))
    w_bio, b_bio = _fit(x[:, :N_BIO], y, c=1.0)
    bio = LinearModel(np.concatenate([w_bio, np.zeros(12)]), b_bio)
    reg = LinearModel(*_fit(x, y, c=0.01))

    rng_resample = rng_for("training_resample", seed, rho_index)
    idx = rng_resample.integers(0, len(y), size=len(y))
    x_b, y_b = x[idx], y[idx]
    if len(np.unique(y_b)) < 2:                      # degenerate resample: logged, not hidden
        refit = a
        degenerate = True
    else:
        refit = LinearModel(*_fit(x_b, y_b, c=1.0))
        degenerate = False

    return {"A": a, "bio": bio, "reg": reg, "refit": refit,
            "constructed": InvertedOnCells(a, (0, 1)),
            "degenerate_resample": degenerate}


PAIR_ROLES: Dict[str, Tuple[str, str]] = {
    "identical": ("A", "A"),
    "refit_pair": ("A", "refit"),
    "bio_vs_site": ("A", "bio"),
    "regularization_pair": ("A", "reg"),
    "constructed_gap_pair": ("A", "constructed"),
}


def pair_models(models: Dict[str, object], pair_id: str) -> Tuple[object, object]:
    a, b = PAIR_ROLES[pair_id]
    return models[a], models[b]


def true_cell_accuracies(model: object) -> np.ndarray:
    return model.cell_accuracies()


def empirical_cell_accuracies(models: Dict[str, object], seed: int, rho_index: int,
                              n_per_cell: int) -> Dict[str, np.ndarray]:
    """Layer-2 plug-in cell accuracies from ONE balanced evaluation sample.

    Every model in a comparison is scored on the same units: the design is paired,
    and pairing is what changes the variance of the estimate (the envelope itself
    depends only on the per-cell mean differences).
    """
    rng = np.random.default_rng(np.random.SeedSequence(
        entropy=ENTROPY, spawn_key=(STREAM["evaluation"], seed, rho_index, n_per_cell)))
    roles = [r for r in ("A", "bio", "reg", "refit", "constructed") if r in models]
    acc = {role: np.empty(N_CELLS) for role in roles}
    for i, (site, label) in enumerate(CELLS):
        x = _sample_cell(rng, site, label, n_per_cell)
        for role in roles:
            model = models[role]
            pred = (model.predict_cell(x, site) if isinstance(model, InvertedOnCells)
                    else model.predict(x))
            acc[role][i] = float((pred == label).mean())
    return acc


# --------------------------------------------------------------------------- #
# masks
# --------------------------------------------------------------------------- #
def _mask_from_indices(indices: Iterable[int]) -> np.ndarray:
    observed = np.ones(N_CELLS, dtype=bool)
    observed[list(indices)] = False
    return observed


def random_k_masks(rng: np.random.Generator, k_grid: Sequence[int],
                   draws: int) -> List[np.ndarray]:
    return [_mask_from_indices(rng.choice(N_CELLS, size=k, replace=False))
            for k in k_grid for _ in range(draws)]


def stress_extreme_masks(contrast: np.ndarray, k_grid: Sequence[int]) -> List[np.ndarray]:
    """Largest |contrast| first; ties broken by ascending cell id, never at random."""
    order = np.lexsort((np.arange(N_CELLS), -np.abs(contrast)))
    return [_mask_from_indices(order[:k]) for k in k_grid]


@lru_cache(maxsize=None)
def _subsets(k: int) -> np.ndarray:
    """All k-subsets of the 16 cells, lexicographic (so argmin breaks ties by cell id)."""
    return np.array(list(itertools.combinations(range(N_CELLS), k)), dtype=int)


def stress_adverse_sign_masks(contrast: np.ndarray, delta_true: float,
                              k_grid: Sequence[int]) -> List[np.ndarray]:
    """Exhaustive: the removal that pushes the standardized estimate furthest wrong.

    Ties are broken by ascending cell id because ``itertools.combinations`` is
    lexicographic and ``argmin`` keeps the first minimiser.
    """
    weighted = Q * contrast
    total = weighted.sum()
    direction = 1.0 if delta_true >= 0 else -1.0     # "wrong" means towards -direction
    masks = []
    for k in k_grid:
        combos = _subsets(k)
        removed = weighted[combos].sum(axis=1)
        omega = Q[combos].sum(axis=1)
        standardized = (total - removed) / (1.0 - omega)
        masks.append(_mask_from_indices(combos[int(np.argmin(direction * standardized))]))
    return masks


def structural_masks(blocks: Sequence[dict]) -> List[np.ndarray]:
    out = []
    for block in blocks:
        sites, label = set(block["sites"]), block["label"]
        out.append(_mask_from_indices(
            [i for i, (s, y) in enumerate(CELLS) if s in sites and y == label]))
    return out


def heterogeneous_masks(rng: np.random.Generator) -> List[np.ndarray]:
    """One reported set: 4 comparisons at each of omega = 1/16, 2/16, 4/16."""
    return [_mask_from_indices(rng.choice(N_CELLS, size=k, replace=False))
            for k in (1, 2, 4) for _ in range(4)]


# --------------------------------------------------------------------------- #
# rules
# --------------------------------------------------------------------------- #
def rule_decisions(acc_a: np.ndarray, acc_b: np.ndarray, observed: np.ndarray,
                   pooled_w: np.ndarray, thresholds: Sequence[float],
                   delta: float = DELTA) -> Dict[str, np.ndarray]:
    """Decisions in {+1 (A > B), -1 (B > A), 0 (abstain)} for every rule.

    ``observed`` is (M, 16) boolean; the accuracy arrays are (M, 16) estimates.
    """
    q = Q[None, :]
    diff = acc_a - acc_b
    obs_sum = (observed * q * diff).sum(axis=1)
    omega = ((~observed) * q).sum(axis=1)
    standardized = obs_sum / (1.0 - omega)
    lower, upper = obs_sum - omega, obs_sum + omega

    pw = pooled_w[None, :] * observed
    pooled = (pw * diff).sum(axis=1) / pw.sum(axis=1)

    # marginal subtraction, computed from per-model envelopes rather than from the
    # paired quantity, so that the claimed identity is exercised and not assumed
    a_obs = (observed * q * acc_a).sum(axis=1)
    b_obs = (observed * q * acc_b).sum(axis=1)
    marg_lower, marg_upper = a_obs - (b_obs + omega), (a_obs + omega) - b_obs

    def threshold_decision(statistic: np.ndarray, t: float) -> np.ndarray:
        return decide(statistic, t)

    def envelope_decision(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return np.where(lo > delta + TIE_TOL, 1,
                        np.where(hi < -delta - TIE_TOL, -1, 0)).astype(np.int8)

    decisions = {
        "pooled": threshold_decision(pooled, delta),
        "standardized_delta": threshold_decision(standardized, delta),
        "support_aware": envelope_decision(lower, upper),
        "marginal_subtraction": envelope_decision(marg_lower, marg_upper),
        "always_abstain": np.zeros(len(omega), dtype=np.int8),
    }
    for t in thresholds:
        decisions[f"standardized_t={t:.6f}"] = threshold_decision(standardized, t)
    return decisions, {"omega": omega, "standardized": standardized,
                       "lower": lower, "upper": upper, "observed_sum": obs_sum}


def decide(statistic: np.ndarray, t) -> np.ndarray:
    """Strict two-sided threshold decision, ties (within TIE_TOL) abstaining."""
    return np.where(statistic > t + TIE_TOL, 1,
                    np.where(statistic < -(t + TIE_TOL), -1, 0)).astype(np.int8)


def t_omega(omega: float, delta: float = DELTA) -> float:
    return (delta + omega) / (1.0 - omega)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def seed_summaries(decisions: np.ndarray, delta_true: float, contained: np.ndarray,
                   delta: float = DELTA) -> Dict[str, np.ndarray]:
    """All rules at once for one seed: decisions is (n_rules, n_comparisons) in {-1,0,1}.

    '| decided' entries are NaN when the rule declared nothing in this replicate --
    NA, not 0, and the caller counts the NaNs rather than dropping them.
    """
    decided = decisions != 0
    violation = np.where(decisions == 1, delta_true <= delta,
                         np.where(decisions == -1, delta_true >= -delta, False))
    sign_error = (decisions * delta_true) < 0
    insufficient = violation & ~sign_error

    n_decided = decided.sum(axis=1)
    out = {
        "n_comparisons": np.full(len(decisions), float(decisions.shape[1])),
        "n_decided": n_decided.astype(float),
        "resolution_rate": decided.mean(axis=1),
        "violation_rate_unconditional": violation.mean(axis=1),
        "sign_error_rate_unconditional": sign_error.mean(axis=1),
        "insufficient_rate_unconditional": insufficient.mean(axis=1),
        "containment_rate": np.full(len(decisions), float(np.mean(contained))),
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        denominator = np.where(n_decided > 0, n_decided, np.nan)
        out["violation_rate_given_decided"] = (violation & decided).sum(axis=1) / denominator
        out["sign_error_rate_given_decided"] = (sign_error & decided).sum(axis=1) / denominator
        out["insufficient_rate_given_decided"] = (insufficient & decided).sum(axis=1) / denominator
    for c in ABSTENTION_COSTS:
        regret = np.where(decisions == 1, max(0.0, -delta_true),
                          np.where(decisions == -1, max(0.0, delta_true),
                                   c * abs(delta_true)))
        out[f"regret_c={c}"] = regret.mean(axis=1)
    return out


# --------------------------------------------------------------------------- #
# caches: the grid refits nothing and resamples no evaluation set twice
# --------------------------------------------------------------------------- #
class PredictorStore:
    """Fits each (seed, rho) once and keeps its true and plug-in cell accuracies."""

    def __init__(self) -> None:
        self._models: Dict[Tuple[int, int], Dict[str, object]] = {}
        self._true: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
        self._empirical: Dict[Tuple[int, int, int], Dict[str, np.ndarray]] = {}

    def models(self, seed: int, rho: float, rho_index: int) -> Dict[str, object]:
        key = (seed, rho_index)
        if key not in self._models:
            self._models[key] = fit_predictors(seed, rho, rho_index)
        return self._models[key]

    def true_accuracies(self, seed: int, rho: float, rho_index: int) -> Dict[str, np.ndarray]:
        key = (seed, rho_index)
        if key not in self._true:
            models = self.models(seed, rho, rho_index)
            self._true[key] = {role: models[role].cell_accuracies()
                               for role in ("A", "bio", "reg", "refit", "constructed")}
        return self._true[key]

    def empirical_accuracies(self, seed: int, rho: float, rho_index: int,
                             n_per_cell: int) -> Dict[str, np.ndarray]:
        key = (seed, rho_index, n_per_cell)
        if key not in self._empirical:
            models = {role: self.models(seed, rho, rho_index)[role]
                      for role in ("A", "bio", "reg", "refit", "constructed")}
            self._empirical[key] = empirical_cell_accuracies(models, seed, rho_index, n_per_cell)
        return self._empirical[key]
