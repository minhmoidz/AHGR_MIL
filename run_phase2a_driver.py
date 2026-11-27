"""Driver for the Phase-2A frozen grid (protocol v2.2).

    python run_phase2a_driver.py --mode profile     # seeds 9000..9019, cost and feasibility
    python run_phase2a_driver.py --mode confirm     # the pre-registered analysis

The driver enumerates every condition in the config and runs every rule on it. It
selects nothing: thresholds, metrics, masks and seeds all come from the frozen
config, and the interpretation of the output is fixed in PHASE2A_PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from soict_siteconfound import phase2a_runner as R

OUT_DIR = Path(__file__).resolve().parent / "soict_siteconfound" / "results" / "phase2a"
RHOS = (0.0, 0.4, 0.8)
N_BOOTSTRAP = 2000
BOOTSTRAP_LEVEL = 0.95
MIN_CONTRIBUTING_FRACTION = 0.10        # config: fewer than 20 of 200 seeds -> interval NA


def build_masks(cond: dict, contrast: np.ndarray, delta_true: float,
                seed: int, cfg: dict) -> np.ndarray:
    family, k, rho_index = cond["family"], cond["k"], cond["rho_index"]
    if family == "random_k":
        rng = R.rng_for("masks", seed, rho_index)
        draws = cfg["masking"]["random_k"]["draws_per_condition"]
        masks = R.random_k_masks(rng, [k] * draws, 1)
    elif family == "stress_extreme":
        masks = R.stress_extreme_masks(contrast, [k])
    elif family == "stress_adverse_sign":
        masks = R.stress_adverse_sign_masks(contrast, delta_true, [k])
    elif family == "structural":
        masks = R.structural_masks(cfg["masking"]["structural"]["blocks"])
    elif family == "heterogeneous_omega":
        masks = R.heterogeneous_masks(R.rng_for("masks", seed, rho_index))
    else:
        raise ValueError(family)
    return np.array(masks)


def conditions(cfg: dict, layer: str) -> List[dict]:
    out = []
    for rho_index, rho in enumerate(RHOS):
        for pair in R.PAIR_IDS:
            for family in ("random_k", "stress_extreme", "stress_adverse_sign"):
                for k in cfg["masking"][family]["k_grid"]:
                    out.append({"rho": rho, "rho_index": rho_index, "pair": pair,
                                "family": family, "k": k})
            out.append({"rho": rho, "rho_index": rho_index, "pair": pair,
                        "family": "structural", "k": None})
        for pair in R.HETEROGENEOUS_PAIRS:
            out.append({"rho": rho, "rho_index": rho_index, "pair": pair,
                        "family": "heterogeneous_omega", "k": None})
    for c in out:
        c["layer"] = layer
    return out


def thresholds_for(omegas: np.ndarray) -> List[float]:
    """The 0.01 grid, plus the exact t_omega values realised in this condition."""
    return sorted(set(R.T_GRID) | {R.t_omega(float(w)) for w in np.unique(omegas)})


def run_condition(cond: dict, seeds: Sequence[int], cfg: dict,
                  n_per_cell: int | None, store: R.PredictorStore) -> dict:
    pooled_w = R.observational_weights(cond["rho"])
    role_a, role_b = R.PAIR_ROLES[cond["pair"]]
    per_seed: Dict[str, List[np.ndarray]] = {}
    rule_names: List[str] = []
    identity = {"n": 0, "mismatches": 0}
    gaps: List[float] = []
    degenerate = 0

    for seed in seeds:
        true_acc = store.true_accuracies(seed, cond["rho"], cond["rho_index"])
        degenerate += int(store.models(seed, cond["rho"], cond["rho_index"])["degenerate_resample"])
        acc_a_true, acc_b_true = true_acc[role_a], true_acc[role_b]
        contrast = acc_a_true - acc_b_true
        delta_true = float((R.Q * contrast).sum())
        gaps.append(delta_true)

        if n_per_cell is None:
            acc_a, acc_b = acc_a_true, acc_b_true
        else:
            est = store.empirical_accuracies(seed, cond["rho"], cond["rho_index"], n_per_cell)
            acc_a, acc_b = est[role_a], est[role_b]

        observed = build_masks(cond, contrast, delta_true, seed, cfg)
        m = len(observed)
        omegas = ((~observed) * R.Q[None, :]).sum(axis=1)
        decisions, stats = R.rule_decisions(
            np.repeat(acc_a[None, :], m, axis=0), np.repeat(acc_b[None, :], m, axis=0),
            observed, pooled_w, thresholds_for(omegas))

        # H1 verification: exact decision equality with standardized at each
        # comparison's own t_omega. A mismatch is a bug, not a finding.
        t_own = np.array([R.t_omega(float(w)) for w in omegas])
        own = R.decide(stats["standardized"], t_own)
        identity["n"] += m
        identity["mismatches"] += int((own != decisions["support_aware"]).sum())

        contained = (stats["lower"] <= delta_true) & (delta_true <= stats["upper"])
        if not rule_names:
            rule_names = list(decisions)
        matrix = np.stack([decisions[name] for name in rule_names])
        summaries = R.seed_summaries(matrix, delta_true, contained)
        # Protocol section 7: abstaining on a comparison whose oracle gap really does
        # exceed delta is a cost in lost decision capacity, so it is reported. It is NOT
        # called avoidable conservatism -- that would require exhibiting a valid tighter
        # bound under the same information. Seeds whose gap is within delta contribute
        # NA here, not 0.
        unresolved = 1.0 - summaries["resolution_rate"]
        if abs(delta_true) <= R.DELTA:
            unresolved = np.full_like(unresolved, np.nan)
        summaries["unresolved_rate_given_gap_above_delta"] = unresolved
        for metric, values in summaries.items():
            per_seed.setdefault(metric, []).append(values)

    stacked = {metric: np.stack(values) for metric, values in per_seed.items()}  # (n_seeds, n_rules)
    return {"condition": cond, "n_per_cell": n_per_cell, "rules": rule_names,
            "metrics": stacked, "identity": identity, "degenerate_resamples": degenerate,
            "true_gap": {"mean": float(np.mean(gaps)), "min": float(np.min(gaps)),
                         "max": float(np.max(gaps)),
                         "share_above_delta": float(np.mean(np.abs(gaps) > R.DELTA))}}


def cluster_bootstrap(values: np.ndarray, rng: np.random.Generator) -> Dict[str, object]:
    """Seed-level cluster bootstrap; NA replicates are counted, never dropped."""
    n = len(values)
    contributing = int(np.sum(~np.isnan(values)))
    if contributing == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "contributing": 0, "status": "NA_no_seed_declared"}
    mean = float(np.nanmean(values))
    if contributing < max(1, int(np.ceil(MIN_CONTRIBUTING_FRACTION * n))):
        return {"mean": mean, "ci_low": np.nan, "ci_high": np.nan,
                "contributing": contributing, "status": "NA_too_few_contributing_replicates"}
    idx = rng.integers(0, n, size=(N_BOOTSTRAP, n))
    with np.errstate(invalid="ignore"):
        means = np.nanmean(values[idx], axis=1)
    means = means[~np.isnan(means)]
    alpha = (1.0 - BOOTSTRAP_LEVEL) / 2.0
    return {"mean": mean, "ci_low": float(np.quantile(means, alpha)),
            "ci_high": float(np.quantile(means, 1 - alpha)),
            "contributing": contributing, "status": "ok"}


def aggregate(result: dict, rng: np.random.Generator) -> List[dict]:
    cond, rows = result["condition"], []
    for r, rule in enumerate(result["rules"]):
        row = {"layer": cond["layer"], "n_per_cell": result["n_per_cell"],
               "rho": cond["rho"], "pair": cond["pair"], "family": cond["family"],
               "k": cond["k"], "rule": rule,
               "true_gap_mean": result["true_gap"]["mean"],
               "true_gap_min": result["true_gap"]["min"],
               "true_gap_share_above_delta": result["true_gap"]["share_above_delta"]}
        for metric, values in result["metrics"].items():
            column = values[:, r]
            if metric in ("n_comparisons", "n_decided"):
                row[metric] = float(np.mean(column))
                continue
            stats = cluster_bootstrap(column, rng)
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_ci_low"] = stats["ci_low"]
            row[f"{metric}_ci_high"] = stats["ci_high"]
            row[f"{metric}_contributing"] = stats["contributing"]
            row[f"{metric}_status"] = stats["status"]
        rows.append(row)
    return rows


def classify_operating_point(rows: pd.DataFrame, violation_metric: str) -> dict:
    """Four exclusive labels; a point on the frontier counts as 'coincides'."""
    family = pd.concat([rows[rows["rule"].str.startswith("standardized_t=")],
                        rows[rows["rule"] == "always_abstain"]])
    adaptive = rows[rows["rule"] == "support_aware"]
    if adaptive.empty or family.empty:
        return {"status": "unavailable"}
    ar = float(adaptive["resolution_rate_mean"].iloc[0])
    av = float(adaptive[violation_metric].iloc[0])
    fr = family["resolution_rate_mean"].to_numpy(dtype=float)
    fv = family[violation_metric].to_numpy(dtype=float)
    keep = ~np.isnan(fv)
    fr, fv = fr[keep], fv[keep]
    if np.isnan(av) or not len(fr):
        return {"status": "unavailable"}

    eps = 1e-12
    coincides = bool(np.any((np.abs(fr - ar) <= eps) & (np.abs(fv - av) <= eps)))
    dominated = bool(np.any((fr >= ar - eps) & (fv <= av + eps) &
                            ((fr > ar + eps) | (fv < av - eps))))
    dominates_all = bool(np.all((ar >= fr - eps) & (av <= fv + eps))
                         and np.all((ar > fr + eps) | (av < fv - eps)))
    label = ("strict_improvement" if dominates_all else
             "dominated" if dominated else
             "coincides" if coincides else "non_dominated_and_distinct")
    return {"status": "ok", "label": label, "adaptive_resolution": ar,
            "adaptive_violation": av, "n_family_points": int(len(fr))}


def best_in_family(rows: pd.DataFrame) -> dict:
    family = rows[rows["rule"].str.startswith("standardized_t=")]
    if family.empty or family["regret_c=0.5_mean"].isna().all():
        return {"status": "unavailable"}
    primary = family.loc[family["regret_c=0.5_mean"].idxmin()]
    out = {"primary_objective": "expected regret at c = 0.5",
           "primary_rule": str(primary["rule"]),
           "primary_regret": float(primary["regret_c=0.5_mean"]),
           "support_aware_regret": float(rows[rows["rule"] == "support_aware"]["regret_c=0.5_mean"].iloc[0]),
           "hindsight": "t* selected on the evaluation data of this run; not a policy "
                        "deployable without a calibration step"}
    feasible = family[(family["resolution_rate_mean"] >= 0.5)
                      & family["violation_rate_given_decided_mean"].notna()]
    if feasible.empty:
        out["secondary_status"] = "INFEASIBLE/NA: no threshold reaches resolution >= 0.5"
    else:
        sec = feasible.loc[feasible["violation_rate_given_decided_mean"].idxmin()]
        out["secondary_status"] = "ok"
        out["secondary_rule"] = str(sec["rule"])
        out["secondary_violation_given_decided"] = float(sec["violation_rate_given_decided_mean"])
        out["secondary_resolution"] = float(sec["resolution_rate_mean"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("profile", "confirm"), required=True)
    parser.add_argument("--l1-seeds", type=int, default=None)
    parser.add_argument("--l2-seeds", type=int, default=None)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    cfg = R.load_config()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cpu0 = resource.getrusage(resource.RUSAGE_SELF)

    if args.mode == "profile":
        n1, n2 = args.l1_seeds or 20, args.l2_seeds or 20
        l1_seeds, l2_seeds = list(range(9000, 9000 + n1)), list(range(9000, 9000 + n2))
        tag = args.tag or "profile"
    else:
        l1_seeds = list(range(args.l1_seeds or 200))
        l2_seeds = list(range(args.l2_seeds or 100))
        tag = args.tag or "confirm"

    rng_boot = np.random.default_rng(np.random.SeedSequence(
        entropy=R.ENTROPY, spawn_key=(R.STREAM["bootstrap"],)))
    store = R.PredictorStore()

    rows: List[dict] = []
    identity = {"n": 0, "mismatches": 0}
    gaps: Dict[str, dict] = {}
    degenerate = 0

    layers = [("L1", None, l1_seeds)]
    layers += [("L2", n, l2_seeds)
               for n in cfg["layers"]["L2_finite_evaluation"]["n_per_cell_grid"]]

    layer_cost: Dict[str, float] = {}
    for layer, n_per_cell, seeds in layers:
        layer_started = time.process_time()
        for cond in conditions(cfg, layer):
            result = run_condition(cond, seeds, cfg, n_per_cell, store)
            rows.extend(aggregate(result, rng_boot))
            identity["n"] += result["identity"]["n"]
            identity["mismatches"] += result["identity"]["mismatches"]
            degenerate += result["degenerate_resamples"]
            gaps[f"{layer}|n={n_per_cell}|rho={cond['rho']}|{cond['pair']}|"
                 f"{cond['family']}|k={cond['k']}"] = result["true_gap"]
        layer_cost[f"{layer}|n={n_per_cell}|n_seeds={len(seeds)}"] = round(
            time.process_time() - layer_started, 1)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / f"{tag}_aggregated.csv.gz", index=False)

    h2 = {}
    hetero = frame[frame["family"] == "heterogeneous_omega"]
    for keys, block in hetero.groupby(["layer", "n_per_cell", "rho", "pair"], dropna=False):
        layer, n_per_cell, rho, pair = keys
        h2[f"{layer}|n={n_per_cell}|rho={rho}|{pair}"] = {
            "classification_unconditional_violation":
                classify_operating_point(block, "violation_rate_unconditional_mean"),
            "classification_violation_given_decided":
                classify_operating_point(block, "violation_rate_given_decided_mean"),
            "best_in_family": best_in_family(block),
        }

    cpu1 = resource.getrusage(resource.RUSAGE_SELF)
    report = {
        "mode": args.mode,
        "config_sha256": R.FROZEN_CONFIG_SHA256,
        "protocol": cfg["protocol_id"],
        "seeds": {"L1": [l1_seeds[0], l1_seeds[-1]], "L2": [l2_seeds[0], l2_seeds[-1]]},
        "n_conditions": int(frame[["layer", "n_per_cell", "rho", "pair", "family", "k"]]
                            .drop_duplicates().shape[0]),
        "n_rows": int(len(frame)),
        "h1_identity_check": {
            "comparisons": identity["n"], "mismatches": identity["mismatches"],
            "verdict": ("decision equality holds" if identity["mismatches"] == 0 else
                        "MISMATCH -- implementation bug or estimand mismatch (protocol section 1)")},
        "degenerate_training_resamples": degenerate,
        "true_gap_by_condition": gaps,
        "h2": h2,
        "cost": {"wall_seconds": round(time.time() - started, 1),
                 "process_cpu_seconds": round((cpu1.ru_utime - cpu0.ru_utime)
                                              + (cpu1.ru_stime - cpu0.ru_stime), 1),
                 "max_rss_mb": round(cpu1.ru_maxrss / 1024.0, 1),
                 "cpu_seconds_by_layer": layer_cost},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pythonhashseed": os.environ.get("PYTHONHASHSEED")},
    }
    (OUT_DIR / f"{tag}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("mode", "n_conditions", "n_rows",
                                             "h1_identity_check", "cost")}, indent=2))


if __name__ == "__main__":
    main()
