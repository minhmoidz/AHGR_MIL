"""
Finite-Sample Confidence Set Engine for CABV (E7 & F5).

Implements provably conservative finite-sample confidence sets and separates
four distinct evaluation outputs:
1. plug_in_envelope: Empirical cell accuracy on observed cells + extreme support bounds on missing cells.
2. population_confidence_set: Simultaneous Clopper-Pearson exact binomial bounds with Bonferroni correction.
3. finite_reference_envelope: Exact deterministic bounds on a fixed finite reference set when items are partially revealed.
4. exploratory_bootstrap_interval: Resampled interval (strictly exploratory, returns None when reps=0).

Assumptions for Population Confidence Set:
- Predictor f is fixed (evaluated out-of-sample).
- Target distribution Q(s, y) over cells c in S x Y is fixed and known.
- Within each observed cell c in O, outcomes are independent Bernoulli(mu_c).
- Simultaneous coverage >= 1 - alpha via Bonferroni correction over observed cells.
"""

from typing import Dict, Tuple, Optional, Any, List
import numpy as np
from scipy import stats


def clopper_pearson_interval(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Exact Clopper-Pearson binomial confidence interval for parameter p
    given k successes in n independent Bernoulli trials.
    Guarantees coverage >= 1 - alpha.
    """
    if not isinstance(n, (int, np.integer)) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"n and k must be integers, got n={type(n)}, k={type(k)}")
    if n < 0 or k < 0:
        raise ValueError(f"n and k must be non-negative, got n={n}, k={k}")
    if k > n:
        raise ValueError(f"k cannot exceed n, got k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if n == 0:
        return (0.0, 1.0)
    if k == 0:
        lower = 0.0
    else:
        lower = float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    if k == n:
        upper = 1.0
    else:
        upper = float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (max(0.0, lower), min(1.0, upper))


def compute_finite_reference_envelope(
    target_weights: Dict[Any, float],
    full_universe: List[Any],
    reference_counts: Dict[Any, int],
    revealed_counts: Dict[Any, int],
    revealed_successes: Optional[Dict[Any, int]] = None,
    revealed_slide_sums: Optional[Dict[Any, float]] = None,
    mode: str = "bernoulli",
) -> Tuple[Optional[Tuple[float, float]], str]:
    """Shared, validated finite-reference envelope arithmetic (H1, round 4).

    Used by BOTH `compute_cabv_confidence_set`'s Output 3 (below) and
    `revision_v4.finite_reference_weights.compute_finite_reference_bounds`, so the two
    engines can never again disagree on empty-cell handling or validation (round-3
    finding: two engines treated empty target-positive reference cells differently).

    Contract: `reference_counts`/`revealed_counts`/`revealed_successes`/`revealed_slide_sums`
    must already be computed from reference METADATA (item IDs), never from a possibly-hidden
    or NaN correctness column -- callers are responsible for that separation (H1 items 1-2).

    Returns (envelope_or_None, status_string). Never raises for a legitimate empty
    target-positive cell; raises ValueError/TypeError/KeyError for malformed input via the
    same checks `compute_cabv_confidence_set` already applies below.
    """
    if mode not in ("bernoulli", "slide_mean"):
        raise ValueError(f"Unknown finite-reference mode: {mode}. Must be 'bernoulli' or 'slide_mean'")

    missing_spec_cells = [
        c for c in full_universe if c not in reference_counts or c not in revealed_counts
    ]
    if missing_spec_cells:
        raise KeyError(f"finite reference spec missing counts for target cells: {missing_spec_cells}")

    if mode == "bernoulli":
        if revealed_successes is None:
            raise TypeError("revealed_successes is required in bernoulli mode")
        missing_succ_cells = [c for c in full_universe if c not in revealed_successes]
        if missing_succ_cells:
            raise KeyError(f"finite reference spec missing revealed_successes for cells: {missing_succ_cells}")
    else:
        if revealed_slide_sums is None:
            raise TypeError("revealed_slide_sums is required in slide_mean mode")
        missing_sum_cells = [c for c in full_universe if c not in revealed_slide_sums]
        if missing_sum_cells:
            raise KeyError(f"finite reference spec missing revealed_slide_sums for cells: {missing_sum_cells}")

    has_zero_reference_target_cell = False
    for c in full_universe:
        N_c = reference_counts[c]
        n_c = revealed_counts[c]
        if not isinstance(N_c, (int, np.integer)) or not isinstance(n_c, (int, np.integer)):
            raise TypeError(f"Counts for cell {c} must be integers, got N_c={type(N_c)}, n_c={type(n_c)}")
        if not np.isfinite(N_c) or not np.isfinite(n_c):
            raise ValueError(f"Counts for cell {c} must be finite, got N_c={N_c}, n_c={n_c}")
        if N_c < 0 or n_c < 0:
            raise ValueError(f"Counts for cell {c} must be non-negative, got N_c={N_c}, n_c={n_c}")
        if n_c > N_c:
            raise ValueError(f"revealed_counts ({n_c}) cannot exceed reference_counts ({N_c}) in cell {c}")

        if mode == "bernoulli":
            k_c = revealed_successes[c]
            if not isinstance(k_c, (int, np.integer)):
                raise TypeError(f"revealed_successes for cell {c} must be integer, got {type(k_c)}")
            if not np.isfinite(k_c) or k_c < 0:
                raise ValueError(f"revealed_successes for cell {c} must be non-negative finite, got {k_c}")
            if k_c > n_c:
                raise ValueError(f"revealed_successes ({k_c}) cannot exceed revealed_counts ({n_c}) in cell {c}")
        else:
            s_sum = revealed_slide_sums[c]
            if not np.isfinite(s_sum) or s_sum < 0.0:
                raise ValueError(f"revealed_slide_sums for cell {c} must be non-negative finite, got {s_sum}")
            if s_sum > float(n_c) + 1e-7:
                raise ValueError(f"revealed_slide_sums ({s_sum}) cannot exceed revealed_counts ({n_c}) in cell {c}")

        if target_weights.get(c, 0.0) > 0.0 and N_c == 0:
            has_zero_reference_target_cell = True

    if has_zero_reference_target_cell:
        return None, "NOT_DEFINED: finite reference set contains zero items for a positive-weight target cell"

    fin_lower = 0.0
    fin_upper = 0.0
    for c in full_universe:
        q_c = target_weights.get(c, 0.0)
        N_c = reference_counts[c]
        n_c = revealed_counts[c]
        unrev = N_c - n_c

        if mode == "bernoulli":
            k_c = revealed_successes[c]
            c_low = k_c / N_c
            c_high = (k_c + unrev) / N_c
        else:
            s_sum = revealed_slide_sums[c]
            c_low = s_sum / N_c
            c_high = (s_sum + unrev) / N_c

        fin_lower += q_c * c_low
        fin_upper += q_c * c_high

    if fin_lower > fin_upper + 1e-9:
        raise RuntimeError(f"Internal error: inverted finite reference envelope ({fin_lower}, {fin_upper})")

    return (float(fin_lower), float(fin_upper)), "ASSESSED"


def compute_cabv_confidence_set(
    cell_counts: Dict[Any, int],
    cell_successes: Dict[Any, int],
    target_weights: Dict[Any, float],
    all_cells: Optional[List[Any]] = None,
    cell_bounds: Optional[Dict[Any, Tuple[float, float]]] = None,
    finite_reference_spec: Optional[Dict[str, Any]] = None,
    alpha: float = 0.05,
    bootstrap_reps: int = 1000,
    seed: Optional[int] = 42
) -> Dict[str, Any]:
    """
    Computes four distinct evaluation metrics/intervals for CABV with strict input validation.

    Args:
        cell_counts: Dict mapping cell c -> total observations n_c in cell.
        cell_successes: Dict mapping cell c -> total correct predictions k_c.
        target_weights: Dict mapping cell c -> Q(c) target weight (finite, non-negative, sums to 1).
        all_cells: Full universe of cells. Automatically includes all keys of target_weights.
        cell_bounds: Optional dict mapping c -> (a_c, b_c) bounds for missing cells (0 <= a_c <= b_c <= 1).
        finite_reference_spec: Optional dict for finite reference analysis containing:
            - 'reference_counts': Dict[c, int] (total items in reference set per cell)
            - 'revealed_counts': Dict[c, int] (revealed items per cell)
            - 'revealed_successes': Dict[c, int] (revealed correct items per cell)
            If None, finite_reference_envelope returns None with status NOT_ASSESSED.
        alpha: Significance level in (0, 1).
        bootstrap_reps: Replicates for exploratory bootstrap. If 0, returns None.
        seed: Random seed.

    Returns:
        Structured dict containing all four outputs and audit details.
    """
    # 1. Validate alpha
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    # 2. Validate target weights
    if not target_weights:
        raise ValueError("target_weights cannot be empty")
    for c, w in target_weights.items():
        if not np.isfinite(w):
            raise ValueError(f"Target weight for cell {c} must be finite, got {w}")
        if w < 0.0:
            raise ValueError(f"Target weight for cell {c} must be non-negative, got {w}")

    total_q = sum(target_weights.values())
    if not np.isclose(total_q, 1.0, atol=1e-5):
        raise ValueError(f"Target weights must sum to 1.0, got {total_q}")

    # 3. Determine cell universe: must include all target cells
    target_cells = set(target_weights.keys())
    if all_cells is None:
        full_universe = sorted(target_cells, key=lambda x: str(x))
    else:
        full_universe = sorted(set(all_cells) | target_cells, key=lambda x: str(x))

    # 4. Validate cell counts and successes
    for c in full_universe:
        n_c = cell_counts.get(c, 0)
        k_c = cell_successes.get(c, 0)
        if not isinstance(n_c, (int, np.integer)) or not isinstance(k_c, (int, np.integer)):
            raise TypeError(f"Cell counts and successes must be integers for cell {c}, got n={type(n_c)}, k={type(k_c)}")
        if n_c < 0 or k_c < 0:
            raise ValueError(f"Cell counts and successes must be non-negative for cell {c}, got n={n_c}, k={k_c}")
        if k_c > n_c:
            raise ValueError(f"Successes k={k_c} cannot exceed total n={n_c} in cell {c}")

    # 5. Validate cell bounds
    if cell_bounds is None:
        cell_bounds = {}
    for c, (a_c, b_c) in cell_bounds.items():
        if not (0.0 <= a_c <= b_c <= 1.0):
            raise ValueError(f"Cell bounds for {c} must satisfy 0 <= a <= b <= 1, got ({a_c}, {b_c})")

    observed_cells = [c for c in full_universe if cell_counts.get(c, 0) > 0]
    missing_cells = [c for c in full_universe if cell_counts.get(c, 0) == 0]

    num_observed = len(observed_cells)
    bonf_alpha = alpha / max(1, num_observed)

    # Output 1: Plug-in Envelope
    plug_in_lower = 0.0
    plug_in_upper = 0.0

    # Output 2: Population Confidence Set
    pop_cs_lower = 0.0
    pop_cs_upper = 0.0

    cell_audit = {}

    for c in full_universe:
        q_c = target_weights.get(c, 0.0)
        a_c, b_c = cell_bounds.get(c, (0.0, 1.0))

        if c in observed_cells:
            n_c = cell_counts[c]
            k_c = cell_successes[c]
            mu_hat_c = k_c / n_c

            l_c, u_c = clopper_pearson_interval(k_c, n_c, alpha=bonf_alpha)

            plug_in_lower += q_c * mu_hat_c
            plug_in_upper += q_c * mu_hat_c

            pop_cs_lower += q_c * l_c
            pop_cs_upper += q_c * u_c

            cell_audit[str(c)] = {
                "status": "OBSERVED",
                "n": n_c,
                "k": k_c,
                "mu_hat": mu_hat_c,
                "ci_lower": l_c,
                "ci_upper": u_c,
                "q": q_c,
            }
        else:
            plug_in_lower += q_c * a_c
            plug_in_upper += q_c * b_c

            pop_cs_lower += q_c * a_c
            pop_cs_upper += q_c * b_c

            cell_audit[str(c)] = {
                "status": "MISSING",
                "n": 0,
                "k": 0,
                "mu_hat": None,
                "a_c": a_c,
                "b_c": b_c,
                "q": q_c,
            }

    # Output 3: Finite-Reference Envelope (F1, F5, G4, H1)
    # If finite_reference_spec is provided, validate and compute exact finite-reference bounds
    # via the shared engine (compute_finite_reference_envelope, above) also used by
    # revision_v4.finite_reference_weights, so both callers apply identical validation and
    # empty-cell handling (round-4 fix: previously these disagreed). Otherwise NOT_ASSESSED.
    if finite_reference_spec is not None:
        if not isinstance(finite_reference_spec, dict):
            raise TypeError("finite_reference_spec must be a dictionary")

        ref_counts = finite_reference_spec.get("reference_counts", {})
        rev_counts = finite_reference_spec.get("revealed_counts", {})
        mode = finite_reference_spec.get("mode", "bernoulli")

        if not isinstance(ref_counts, dict) or not isinstance(rev_counts, dict):
            raise TypeError("reference_counts and revealed_counts must be dictionaries")

        rev_succs = finite_reference_spec.get("revealed_successes")
        if rev_succs is not None and not isinstance(rev_succs, dict):
            raise TypeError("revealed_successes must be a dictionary in bernoulli mode")
        rev_sums = finite_reference_spec.get("revealed_slide_sums")
        if rev_sums is not None and not isinstance(rev_sums, dict):
            raise TypeError("revealed_slide_sums must be a dictionary in slide_mean mode")

        finite_ref_envelope, finite_ref_status = compute_finite_reference_envelope(
            target_weights=target_weights,
            full_universe=full_universe,
            reference_counts=ref_counts,
            revealed_counts=rev_counts,
            revealed_successes=rev_succs,
            revealed_slide_sums=rev_sums,
            mode=mode,
        )
    else:
        finite_ref_envelope = None
        finite_ref_status = "NOT_ASSESSED: finite_reference_spec not provided"

    # Output 4: Exploratory Bootstrap Interval
    # If bootstrap_reps == 0, report None (NOT_COMPUTED) rather than masquerading plug-in as bootstrap!
    if bootstrap_reps > 0:
        rng = np.random.default_rng(seed)
        boot_lowers = []
        boot_uppers = []

        for _ in range(bootstrap_reps):
            b_low = 0.0
            b_high = 0.0
            for c in full_universe:
                q_c = target_weights.get(c, 0.0)
                a_c, b_c = cell_bounds.get(c, (0.0, 1.0))
                if c in observed_cells:
                    n_c = cell_counts[c]
                    k_c = cell_successes[c]
                    p_hat = k_c / n_c
                    k_star = rng.binomial(n_c, p_hat)
                    mu_star = k_star / n_c
                    b_low += q_c * mu_star
                    b_high += q_c * mu_star
                else:
                    b_low += q_c * a_c
                    b_high += q_c * b_c
            boot_lowers.append(b_low)
            boot_uppers.append(b_high)

        boot_cs_lower = float(np.percentile(boot_lowers, 100.0 * (alpha / 2.0)))
        boot_cs_upper = float(np.percentile(boot_uppers, 100.0 * (1.0 - alpha / 2.0)))
        exploratory_bootstrap: Optional[Tuple[float, float]] = (boot_cs_lower, boot_cs_upper)
    else:
        exploratory_bootstrap = None

    return {
        "plug_in_envelope": (float(plug_in_lower), float(plug_in_upper)),
        "population_confidence_set": (float(pop_cs_lower), float(pop_cs_upper)),
        "finite_reference_envelope": finite_ref_envelope,
        "finite_reference_status": finite_ref_status,
        "exploratory_bootstrap_interval": exploratory_bootstrap,
        "missing_target_mass": float(sum(target_weights.get(c, 0.0) for c in missing_cells)),
        "observed_cells_count": len(observed_cells),
        "missing_cells_count": len(missing_cells),
        "alpha": alpha,
        "bonferroni_cell_alpha": bonf_alpha,
        "cell_audit": cell_audit,
    }
