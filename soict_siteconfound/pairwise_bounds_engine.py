"""Support-Aware Pairwise Model Comparison and Dominance Engine.

Formalizes partial identification for comparative accuracy difference under
partially supported observational benchmark registries. TWO distinct estimands
are implemented; a report must name which one it uses.

(1) Single-collection contrast (``compute_pairwise_bounds``). One frozen pair
    (A, B) evaluated on one pooled record set with support O:

        Delta_Q(A, B) = Acc_Q(A) - Acc_Q(B),
        envelope [Delta_O - omega, Delta_O + omega],  omega = sum_{c not in O} Q(c).

    The envelope has width 2*omega, not omega: each of A and B can move by at
    most omega on the absent cells and they can move in opposite directions.

(2) Fold-aggregated contrast (``fold_aggregated_pairwise_bounds``). The object
    actually produced by an out-of-fold protocol is not one pair evaluated five
    times but a finite collection of five pairs (A_k, B_k), predictor k being
    the one trained without fold k:

        Delta = sum_k pi_k * Delta_{Q,k}(A_k, B_k),   pi_k = n_k / N,

    where the SAME target Q is used in every fold but the support O_k is the
    support of fold k's test records only. Per-fold envelopes combine as
    L = sum_k pi_k L_k and U = sum_k pi_k U_k, so the aggregate missing mass is
    sum_k pi_k omega_k >= omega and the aggregate width is 2 * sum_k pi_k omega_k.

    Estimand (2) is the one that matches the single-model fixed-collection
    envelope in ``bounds_engine.fixed_collection_accuracy_bounds``. Mixing (1)
    and (2) in one table compares two different quantities.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


def compute_paired_differences(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    id_col: Any = "patient_id",
    label_col: str = "label",
    pred_col: str = "prediction",
    cell_col: str = "cell",
    require_full_match: bool = True,
    meta_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Joins predictions from model A and model B on a shared evaluation-unit key.

    Returns a DataFrame containing unit outcomes and difference:
        D_i = 1{A(X_i) == Y_i} - 1{B(X_i) == Y_i} in {-1, 0, 1}

    Args:
        id_col: Evaluation-unit key. May be a single column name or a list of
            column names forming a composite key (e.g. ``["slide_id", "patch_id"]``).
        require_full_match: If True, every row of both inputs must participate in the
            join; otherwise raise. Set False only when an asymmetric evaluation set is
            intended, in which case the unmatched counts are attached to ``df.attrs``.
        meta_cols: Extra unit-level columns (e.g. ``["fold"]``) carried through the
            join. Like ``label_col`` and ``cell_col`` they must agree between the two
            artifacts wherever both carry them: a unit assigned to different folds by
            A and B means the two files describe different protocols, not a pairing.

    Fails closed rather than silently deduplicating: a key that is not unique within
    either input is a specification error, because dropping the duplicates picks an
    arbitrary row and can pair records belonging to different slides or labels.
    """
    key = [id_col] if isinstance(id_col, str) else list(id_col)

    for name, df in (("A", df_a), ("B", df_b)):
        missing = [k for k in key if k not in df.columns]
        if missing:
            raise ValueError(f"Model {name} is missing join key column(s) {missing}")

    # Fail closed on non-unique keys. Previously this silently called
    # drop_duplicates(subset=[id_col]), which on Camelyon paired 427 records across
    # *different slides* and 211 across *different labels* because patch_id repeats
    # between slides.
    for name, df in (("A", df_a), ("B", df_b)):
        n_dup = int(df.duplicated(subset=key).sum())
        if n_dup:
            raise ValueError(
                f"Join key {key} is not unique in model {name}: {n_dup} duplicate rows "
                f"({df[key].drop_duplicates().shape[0]} unique of {len(df)}). "
                "Supply a key that uniquely identifies an evaluation unit "
                "(e.g. ['slide_id', 'patch_id'] rather than ['patch_id'])."
            )

    carried = [cell_col] + [c for c in meta_cols if c != cell_col]
    missing_meta = [c for c in meta_cols if c not in df_a.columns]
    if missing_meta:
        raise ValueError(f"Model A is missing requested meta column(s) {missing_meta}")

    cols_a = list(key) + [label_col, pred_col]
    cols_a += [c for c in carried if c in df_a.columns]

    # Carry B's label/cell/meta through the join so that metadata disagreement between
    # the two artifacts is detectable instead of being masked by A's copy.
    cols_b = list(key) + [pred_col]
    check_cols = [c for c in ([label_col] + carried)
                  if c in df_b.columns and c in df_a.columns]
    cols_b += check_cols

    sub_a = df_a[cols_a]
    sub_b = df_b[cols_b]

    merged = pd.merge(sub_a, sub_b, on=key, suffixes=("_A", "_B"))
    if len(merged) == 0:
        raise ValueError(f"No shared evaluation units between models on key {key}")

    # Metadata agreement: the same unit must carry the same label and cell in both
    # artifacts, otherwise the two files describe different evaluation splits.
    for col in check_cols:
        lhs, rhs = f"{col}_A", f"{col}_B"
        if lhs in merged.columns and rhs in merged.columns:
            bad = merged[lhs].astype(str).ne(merged[rhs].astype(str))
            n_bad = int(bad.sum())
            if n_bad:
                raise ValueError(
                    f"Metadata column '{col}' disagrees between models on {n_bad} of "
                    f"{len(merged)} paired units. The two prediction artifacts do not "
                    "describe the same evaluation split."
                )
            merged = merged.drop(columns=[rhs]).rename(columns={lhs: col})

    n_unmatched_a = len(df_a) - len(merged)
    n_unmatched_b = len(df_b) - len(merged)
    if require_full_match and (n_unmatched_a or n_unmatched_b):
        raise ValueError(
            f"Incomplete pairing on key {key}: {n_unmatched_a} unmatched rows in model A "
            f"and {n_unmatched_b} in model B ({len(merged)} paired). Pass "
            "require_full_match=False only if an asymmetric evaluation set is intended."
        )

    correct_a = (merged[f"{pred_col}_A"] == merged[label_col]).astype(int)
    correct_b = (merged[f"{pred_col}_B"] == merged[label_col]).astype(int)
    
    merged["correct_A"] = correct_a
    merged["correct_B"] = correct_b
    merged["diff"] = correct_a - correct_b  # D_i in {-1, 0, 1}
    merged["concordant"] = (correct_a == correct_b).astype(int)
    merged.attrs["join_key"] = key
    merged.attrs["n_unmatched_A"] = n_unmatched_a
    merged.attrs["n_unmatched_B"] = n_unmatched_b
    merged.attrs["n_paired"] = len(merged)
    return merged


def compute_pairwise_bounds(
    df_paired: pd.DataFrame,
    target_q: Dict[Any, float],
    cell_col: str = "cell",
    discrepancy_bound: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes the plug-in missing-support envelope for Delta_Q(A, B).

    Single-collection estimand (1) in the module docstring. This is an OUTER
    envelope on the target contrast, obtained by substituting sample cell means for
    the unknown cell contrasts on observed support and taking the worst case over
    unobserved cells. Theorem 2 of the manuscript gives a SUFFICIENT condition for
    it to be the sharp identified region (the achievable missing-cell contrasts
    reach -1 and +1 jointly); that condition is not necessary, and for predictor
    pairs with restricted achievable ranges -- most obviously A == B, where
    Delta_Q == 0 identically -- the envelope is strictly conservative. It carries NO
    coverage statement: sampling error in the observed cell means is not represented.

    Args:
        df_paired: DataFrame with 'diff' in {-1, 0, 1} and cell_col
        target_q: Dict mapping each target cell c in T to probability mass Q(c)
        cell_col: Column indicating cell identifier
        discrepancy_bound: Optional upper bound on missing-cell disagreement rho in [0, 1]
    
    Returns:
        Dict with keys:
            - 'observed_diff': target-weighted difference on observed support O
            - 'missing_mass': total target mass on unobserved cells omega
            - 'lower_bound': outer lower bound on Delta_Q(A, B)
            - 'upper_bound': outer upper bound on Delta_Q(A, B)
            - 'width': interval width, equal to 2 * missing_mass * rho. For the
              default rho = 1 the pairwise width is 2 * omega, twice the width of a
              single-model accuracy envelope on the same target.
            - 'n_observed_units': total evaluation units observed
            - 'observed_cells': list of observed cells
            - 'missing_cells': list of missing target cells
    """
    if not target_q:
        raise ValueError("Target Q is empty; declare the target cell universe explicitly")
    negative = {c: w for c, w in target_q.items() if w < 0}
    if negative:
        raise ValueError(f"Target Q has negative mass on cells: {sorted(negative)}")
    total_q = sum(target_q.values())
    if not np.isclose(total_q, 1.0, atol=1e-5):
        raise ValueError(f"Target Q must sum to 1.0, got {total_q:.6f}")

    observed_in_data = set(df_paired[cell_col].unique())
    target_universe = set(target_q.keys())
    
    observed_cells = target_universe.intersection(observed_in_data)
    missing_cells = target_universe.difference(observed_cells)
    
    # Calculate cell-level mean differences on observed support
    cell_stats = df_paired.groupby(cell_col)["diff"].agg(
        mean_diff="mean",
        count="count",
        var_diff="var"
    )
    
    obs_diff = 0.0
    obs_mass = 0.0
    var_obs = 0.0
    
    for c in observed_cells:
        q_c = target_q[c]
        d_c = cell_stats.loc[c, "mean_diff"]
        n_c = cell_stats.loc[c, "count"]
        v_c = cell_stats.loc[c, "var_diff"] if not np.isnan(cell_stats.loc[c, "var_diff"]) else 0.0
        
        obs_diff += q_c * d_c
        obs_mass += q_c
        var_obs += (q_c ** 2) * (v_c / max(n_c, 1))
        
    missing_mass = sum(target_q[c] for c in missing_cells)
    
    rho = 1.0 if discrepancy_bound is None else min(max(discrepancy_bound, 0.0), 1.0)
    bound_slack = missing_mass * rho
    
    lower = obs_diff - bound_slack
    upper = obs_diff + bound_slack
    
    return {
        "observed_diff": float(obs_diff),
        "observed_mass": float(obs_mass),
        "missing_mass": float(missing_mass),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "width": float(upper - lower),
        "std_error_obs": float(np.sqrt(var_obs)),
        "n_observed_units": int(len(df_paired)),
        "n_observed_cells": len(observed_cells),
        "n_missing_cells": len(missing_cells),
        "observed_cells": list(observed_cells),
        "missing_cells": list(missing_cells),
    }


def fold_aggregated_pairwise_bounds(
    df_paired: pd.DataFrame,
    target_q: Dict[Any, float],
    cell_col: str = "cell",
    fold_col: str = "fold",
    weight_scheme: str = "patient_count",
    discrepancy_bound: Optional[float] = None,
) -> Dict[str, Any]:
    """Fold-aggregated missing-support envelope, estimand (2) of the module docstring.

    The out-of-fold protocol does not produce one pair (A, B) scored five times: it
    produces a finite collection of five pairs (A_k, B_k), where A_k and B_k are the
    predictors trained without fold k and evaluated only on fold k's test records.
    The comparative estimand is therefore

        Delta = sum_k pi_k * Delta_{Q,k}(A_k, B_k),

    with the SAME declared target Q in every fold, fold-specific support O_k (the
    cells carrying fold-k test records), and outcome-independent weights pi_k.
    Because O_k omits cells that other folds do observe, omega_k >= omega and the
    aggregate missing mass sum_k pi_k omega_k is strictly larger than the pooled
    registry missing mass whenever any cell's records concentrate in a subset of
    folds. Pooling the records first and taking one envelope answers a DIFFERENT
    question (how one fixed pair would do on the union of supports) and is not
    comparable with the single-model fixed-collection envelope.

    Args:
        weight_scheme: 'patient_count' (pi_k = n_k / N) or 'uniform' (pi_k = 1/K).
            Either is admissible; the choice is declared before any fold's outcome
            is inspected and must be reported, not silently defaulted.
        discrepancy_bound: optional missing-cell disagreement ceiling rho, applied
            identically in every fold.

    Returns a dict with the same keys as ``compute_pairwise_bounds`` plus
    ``per_fold`` (one record per fold) and ``fold_weights``. At aggregate level
    ``observed_cells`` is the UNION over folds (cells some fold observes) and
    ``missing_cells`` the INTERSECTION (cells no fold observes, i.e. registry-absent);
    neither drives the bounds, which are formed fold by fold.
    """
    if fold_col not in df_paired.columns:
        raise ValueError(
            f"Fold column '{fold_col}' is absent from the paired frame. The "
            "fold-aggregated estimand cannot be formed from pooled records; carry "
            "the fold label through compute_paired_differences(meta_cols=['fold'])."
        )
    folds = sorted(df_paired[fold_col].unique())
    if not folds:
        raise ValueError("No folds present in the paired frame")
    total_n = len(df_paired)

    if weight_scheme == "patient_count":
        weights = {k: float((df_paired[fold_col] == k).sum()) / total_n for k in folds}
    elif weight_scheme == "uniform":
        weights = {k: 1.0 / len(folds) for k in folds}
    else:
        raise ValueError(f"unknown weight_scheme {weight_scheme!r}")

    per_fold: List[Dict[str, Any]] = []
    lower = upper = obs_diff = obs_mass = missing_mass = 0.0
    var_obs = 0.0
    observed_cells: set = set()
    missing_cells: set = set(target_q.keys())

    for k in folds:
        rows = df_paired[df_paired[fold_col] == k]
        b_k = compute_pairwise_bounds(
            rows, target_q, cell_col=cell_col, discrepancy_bound=discrepancy_bound
        )
        pi_k = weights[k]
        lower += pi_k * b_k["lower_bound"]
        upper += pi_k * b_k["upper_bound"]
        obs_diff += pi_k * b_k["observed_diff"]
        obs_mass += pi_k * b_k["observed_mass"]
        missing_mass += pi_k * b_k["missing_mass"]
        var_obs += (pi_k ** 2) * (b_k["std_error_obs"] ** 2)
        observed_cells |= set(b_k["observed_cells"])
        missing_cells &= set(b_k["missing_cells"])
        per_fold.append({
            "fold": k.item() if hasattr(k, "item") else k,
            "weight": pi_k,
            "n_units": b_k["n_observed_units"],
            "observed_mass": b_k["observed_mass"],
            "missing_mass": b_k["missing_mass"],
            "observed_diff": b_k["observed_diff"],
            "lower_bound": b_k["lower_bound"],
            "upper_bound": b_k["upper_bound"],
            "width": b_k["width"],
            "n_observed_cells": b_k["n_observed_cells"],
            "n_missing_cells": b_k["n_missing_cells"],
        })

    return {
        "estimand": "fold_aggregated",
        "formula": "sum_k pi_k Delta_{Q,k}(A_k, B_k)",
        "weight_scheme": weight_scheme,
        "observed_diff": float(obs_diff),
        "observed_mass": float(obs_mass),
        "missing_mass": float(missing_mass),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "width": float(upper - lower),
        # Fold test sets are disjoint, but the five predictors share training records,
        # so this treats the fold contrasts as independent and is a lower bound on the
        # true sampling variability. It carries no coverage statement either way.
        "std_error_obs": float(np.sqrt(var_obs)),
        "n_observed_units": int(total_n),
        "n_folds": len(folds),
        "n_observed_cells": len(observed_cells),
        "n_missing_cells": len(missing_cells),
        "observed_cells": sorted(observed_cells),
        "missing_cells": sorted(missing_cells),
        "fold_weights": {(k.item() if hasattr(k, "item") else k): weights[k]
                         for k in folds},
        "per_fold": per_fold,
    }


def decide_pairwise(
    bounds: Dict[str, Any],
    margin: float = 0.0,
) -> str:
    """Applies the decision rule given comparative bounds and a superiority margin.

    ``margin`` is a practical superiority threshold delta >= 0, not an equivalence
    margin: UNRESOLVED means the evidence does not settle an ordering, NOT that the
    two models have been shown equivalent. No equivalence test is performed here.

    Returns:
        'A_BEATS_B' if lower_bound > margin
        'B_BEATS_A' if upper_bound < -margin
        'UNRESOLVED' otherwise
    """
    lower = bounds["lower_bound"]
    upper = bounds["upper_bound"]
    
    if lower > margin:
        return "A_BEATS_B"
    elif upper < -margin:
        return "B_BEATS_A"
    else:
        return "UNRESOLVED"


def naive_pooled_difference(
    df_paired: pd.DataFrame,
) -> float:
    """Computes naive sample-average accuracy difference without target weighting."""
    return float(df_paired["diff"].mean())


def naive_standardized_difference(
    df_paired: pd.DataFrame,
    target_q: Dict[Any, float],
    cell_col: str = "cell",
) -> float:
    """Computes standardized accuracy difference renormalized only on observed cells.
    
    Renormalizes target weights Q_renorm(c) = Q(c) / sum_{c in O} Q(c).
    Silently ignores missing cells, violating the target specification.
    """
    observed_in_data = set(df_paired[cell_col].unique())
    target_universe = set(target_q.keys())
    observed_cells = target_universe.intersection(observed_in_data)
    
    obs_mass = sum(target_q[c] for c in observed_cells)
    if obs_mass <= 0:
        return 0.0
        
    cell_means = df_paired.groupby(cell_col)["diff"].mean()
    diff_std = sum((target_q[c] / obs_mass) * cell_means.loc[c] for c in observed_cells)
    return float(diff_std)


def build_dominance_graph(
    models_dict: Dict[str, pd.DataFrame],
    target_q: Dict[Any, float],
    margin: float = 0.0,
    id_col: str = "patient_id",
    label_col: str = "label",
    pred_col: str = "prediction",
    cell_col: str = "cell",
    fold_col: Optional[str] = None,
    weight_scheme: str = "patient_count",
) -> Dict[str, Any]:
    """Computes all pairwise support-aware comparisons across a collection of models.

    Constructs the directed dominance graph and non-dominated candidate set.

    ``fold_col`` selects the estimand. ``None`` pools every record into a single
    support and evaluates estimand (1). Naming a column (e.g. ``"fold"``) evaluates
    the fold-aggregated estimand (2), which is the one an out-of-fold protocol
    actually produces and the one that matches the single-model fixed-collection
    envelope. A benchmark table must not mix the two.
    """
    model_names = sorted(list(models_dict.keys()))
    n_models = len(model_names)
    
    comparisons = {}
    edges = []
    in_degrees = {m: 0 for m in model_names}
    out_degrees = {m: 0 for m in model_names}
    
    for i in range(n_models):
        for j in range(i + 1, n_models):
            mA = model_names[i]
            mB = model_names[j]
            
            df_p = compute_paired_differences(
                models_dict[mA], models_dict[mB],
                id_col=id_col, label_col=label_col,
                pred_col=pred_col, cell_col=cell_col,
                meta_cols=() if fold_col is None else (fold_col,),
            )
            if fold_col is None:
                bounds = compute_pairwise_bounds(df_p, target_q, cell_col=cell_col)
            else:
                bounds = fold_aggregated_pairwise_bounds(
                    df_p, target_q, cell_col=cell_col, fold_col=fold_col,
                    weight_scheme=weight_scheme,
                )
            verdict = decide_pairwise(bounds, margin=margin)
            
            comparisons[(mA, mB)] = {
                "bounds": bounds,
                "verdict": verdict,
                "naive_pooled": naive_pooled_difference(df_p),
                "naive_standardized": naive_standardized_difference(df_p, target_q, cell_col=cell_col),
            }
            
            if verdict == "A_BEATS_B":
                edges.append((mA, mB))
                out_degrees[mA] += 1
                in_degrees[mB] += 1
            elif verdict == "B_BEATS_A":
                edges.append((mB, mA))
                out_degrees[mB] += 1
                in_degrees[mA] += 1
                
    # Candidate set: models not dominated by any other model (in-degree == 0)
    candidate_set = [m for m, deg in in_degrees.items() if deg == 0]
    
    return {
        "models": model_names,
        "estimand": "pooled_single_collection" if fold_col is None else "fold_aggregated",
        "fold_col": fold_col,
        "weight_scheme": None if fold_col is None else weight_scheme,
        "comparisons": comparisons,
        "edges": edges,
        "in_degrees": in_degrees,
        "out_degrees": out_degrees,
        "candidate_set": candidate_set,
        "unique_winner": candidate_set[0] if len(candidate_set) == 1 and out_degrees[candidate_set[0]] == n_models - 1 else None,
        "n_resolved_pairs": len(edges),
        "total_pairs": n_models * (n_models - 1) // 2,
        "resolution_rate": len(edges) / max(1, n_models * (n_models - 1) // 2),
    }
