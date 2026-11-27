"""Prospective v5 E8 multi-mask/multi-target finite-reference audit.

Selection and evaluation are deliberately separated.  ``BudgetedAuditor`` sees only the
metadata table; this runner attaches correctness only after each trajectory returns its chosen
slide IDs.  Widths are then evaluated through the shared v4 finite-reference engine, so this
experiment cannot accidentally reuse a hidden-correctness denominator.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soict_siteconfound.revision_v4.budgeted_audit import BudgetedAuditor, compute_auwbc
from soict_siteconfound.revision_v4.confidence_set_engine import compute_finite_reference_envelope
from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "soict_siteconfound/revision_v5/e8_multimask_config.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cell_id(center: str, label: int) -> str:
    return f"{center}::{int(label)}"


def target_definitions(df: pd.DataFrame) -> dict[str, dict[tuple[str, int], float]]:
    centers = sorted(df["center"].astype(str).unique())
    labels = sorted(int(v) for v in df["label"].unique())
    cells = [(center, label) for center in centers for label in labels]
    uniform = {cell: 1.0 / len(cells) for cell in cells}
    # This target is metadata-only and uses the reference *slide* center marginal, matching
    # the primary unit rather than patch counts or accuracy.
    slide_centers = df[["slide_id", "center"]].drop_duplicates().copy()
    center_marginal = slide_centers["center"].astype(str).value_counts(normalize=True).to_dict()
    center_label = {
        (center, label): float(center_marginal[center]) / len(labels)
        for center in centers for label in labels
    }
    if not np.isclose(sum(center_label.values()), 1.0):
        raise AssertionError("secondary target does not sum to one")
    return {
        "primary_uniform_center_label": uniform,
        "secondary_reference_center_marginal_label_uniform": center_label,
    }


def truth_by_weighting(df: pd.DataFrame, target: dict[tuple[str, int], float]) -> tuple[float, float]:
    grouped = df.groupby(["center", "label"], sort=True)
    slide_means = grouped.apply(
        lambda g: g.groupby("slide_id")["correct"].mean().mean(), include_groups=False
    ).to_dict()
    patch_means = grouped["correct"].mean().to_dict()
    primary = sum(target[(str(c), int(y))] * float(slide_means[(c, y)]) for c, y in target)
    sensitivity = sum(target[(str(c), int(y))] * float(patch_means[(c, y)]) for c, y in target)
    return float(primary), float(sensitivity)


def finite_widths_from_revealed(
    *, target: dict[tuple[str, int], float], cells: list[tuple[str, int]], totals: dict[str, dict[str, int]],
    revealed: dict[str, dict[str, float | int]],
) -> tuple[float, float]:
    string_target = {cell_id(c, y): q for (c, y), q in target.items()}
    universe = [cell_id(c, y) for c, y in cells]
    ref_slides = {key: int(totals[key]["slides"]) for key in universe}
    ref_patches = {key: int(totals[key]["patches"]) for key in universe}
    rev_slides = {key: int(revealed[key]["slides"]) for key in universe}
    rev_patches = {key: int(revealed[key]["patches"]) for key in universe}
    rev_slide_sums = {key: float(revealed[key]["slide_sum"]) for key in universe}
    rev_successes = {key: int(revealed[key]["successes"]) for key in universe}
    primary, primary_status = compute_finite_reference_envelope(
        target_weights=string_target, full_universe=universe, reference_counts=ref_slides,
        revealed_counts=rev_slides, revealed_slide_sums=rev_slide_sums, mode="slide_mean",
    )
    sensitivity, sensitivity_status = compute_finite_reference_envelope(
        target_weights=string_target, full_universe=universe, reference_counts=ref_patches,
        revealed_counts=rev_patches, revealed_successes=rev_successes, mode="bernoulli",
    )
    if primary is None or sensitivity is None:
        raise RuntimeError(f"unexpected zero-reference target cell: {primary_status}; {sensitivity_status}")
    return float(primary[1] - primary[0]), float(sensitivity[1] - sensitivity[0])


def build_slide_contributions(df: pd.DataFrame, cells: list[tuple[str, int]]) -> tuple[dict[str, dict[str, dict[str, float | int]]], dict[str, dict[str, int]]]:
    ids = [cell_id(c, y) for c, y in cells]
    contributions: dict[str, dict[str, dict[str, float | int]]] = {}
    for slide, group in df.groupby("slide_id", sort=False):
        record = {key: {"slides": 0, "patches": 0, "slide_sum": 0.0, "successes": 0} for key in ids}
        for (center, label), cell_group in group.groupby(["center", "label"]):
            key = cell_id(str(center), int(label))
            record[key] = {
                "slides": 1,
                "patches": int(len(cell_group)),
                "slide_sum": float(cell_group["correct"].mean()),
                "successes": int(cell_group["correct"].sum()),
            }
        contributions[str(slide)] = record
    totals = {key: {"slides": 0, "patches": 0} for key in ids}
    for record in contributions.values():
        for key in ids:
            totals[key]["slides"] += int(record[key]["slides"])
            totals[key]["patches"] += int(record[key]["patches"])
    if any(value["slides"] == 0 or value["patches"] == 0 for value in totals.values()):
        raise RuntimeError("a positive-weight target cell has zero reference support")
    return contributions, totals


def apply_slides(slide_ids: set[str], contributions: dict[str, dict[str, dict[str, float | int]]], cells: list[tuple[str, int]]) -> dict[str, dict[str, float | int]]:
    state = {cell_id(c, y): {"slides": 0, "patches": 0, "slide_sum": 0.0, "successes": 0} for c, y in cells}
    for slide in slide_ids:
        for key, values in contributions[slide].items():
            for metric in state[key]:
                state[key][metric] += values[metric]
    return state


def add_slide_to_state(state: dict[str, dict[str, float | int]], slide: str, contributions: dict[str, dict[str, dict[str, float | int]]]) -> None:
    for key, values in contributions[slide].items():
        for metric in state[key]:
            state[key][metric] += values[metric]


def direct_widths(target: dict[tuple[str, int], float], cells: list[tuple[str, int]], totals: dict[str, dict[str, int]], state: dict[str, dict[str, float | int]]) -> tuple[float, float]:
    primary = 0.0
    sensitivity = 0.0
    for center, label in cells:
        key = cell_id(center, label)
        q = target[(center, label)]
        primary += q * (1.0 - float(state[key]["slides"]) / totals[key]["slides"])
        sensitivity += q * (1.0 - float(state[key]["patches"]) / totals[key]["patches"])
    return float(primary), float(sensitivity)


def first_threshold(history: pd.DataFrame, metric: str, threshold: float) -> tuple[float | None, bool]:
    hit = history[history[metric] <= threshold + 1e-12]
    if hit.empty:
        return None, True
    return float(hit.iloc[0]["actual_budget_spent"]), False


def metadata_policy_trajectory(auditor: BudgetedAuditor, policy: str, seed: int, horizon: int, initial_revealed: set[str]) -> pd.DataFrame:
    """Fast, metadata-only equivalent of v4 ``BudgetedAuditor.run_policy``.

    The full v4 method constructs a pandas DataFrame for every trajectory.  This version keeps
    the same candidate ordering, RNG calls, ties, fallback rules, and one-slide cost, but only
    returns fields required by the v5 evaluator.  ``run`` checks it against the v4 implementation
    before each output chunk, so a speed optimization cannot silently redefine a policy.
    """
    rng = np.random.default_rng(seed)
    revealed = set(str(s) for s in initial_revealed)
    available = [s for s in auditor.all_slide_ids if s not in revealed]
    rev_slides = {cell: 0 for cell in auditor.all_cells}
    for slide in revealed:
        for cell in auditor.slide_catalog[slide]["cells"]:
            if cell in rev_slides:
                rev_slides[cell] += 1
    rows = [{"step": 0, "budget_axis": 0.0, "actual_budget_spent": 0.0, "acquired_slide": None, "pool_exhausted": False}]
    spent = 0.0
    for step in range(1, horizon + 1):
        if not available:
            rows.append({"step": step, "budget_axis": step * auditor.cost_per_slide, "actual_budget_spent": spent, "acquired_slide": None, "pool_exhausted": True})
            continue
        if policy == "uniform_groups":
            chosen = available.pop(rng.integers(0, len(available)))
        elif policy == "uniform_cells":
            incomplete = [c for c in auditor.all_cells if rev_slides[c] < auditor.cell_reference_slides[c]]
            if incomplete:
                target_cell = incomplete[rng.integers(0, len(incomplete))]
                candidates = [s for s in available if target_cell in auditor.slide_catalog[s]["cells"]]
                if candidates:
                    chosen = candidates[rng.integers(0, len(candidates))]
                    available.remove(chosen)
                else:
                    chosen = available.pop(rng.integers(0, len(available)))
            else:
                chosen = available.pop(rng.integers(0, len(available)))
        elif policy == "missing_cell_prioritized":
            zero = [c for c in auditor.all_cells if rev_slides[c] == 0]
            if zero:
                target_cell = zero[rng.integers(0, len(zero))]
                candidates = [s for s in available if target_cell in auditor.slide_catalog[s]["cells"]]
                if candidates:
                    chosen = candidates[rng.integers(0, len(candidates))]
                    available.remove(chosen)
                else:
                    chosen = available.pop(rng.integers(0, len(available)))
            else:
                chosen = available.pop(rng.integers(0, len(available)))
        elif policy == "target_weighted":
            scores = []
            for slide in available:
                score = 0.0
                for cell in auditor.slide_catalog[slide]["cells"]:
                    total = auditor.cell_reference_slides.get(cell, 0)
                    if total > 0:
                        score += auditor.target_q.get(cell, 0.0) * max(0, total - rev_slides[cell]) / total
                scores.append(score)
            scores = np.asarray(scores, dtype=float)
            if scores.sum() <= 0:
                chosen = available.pop(rng.integers(0, len(available)))
            else:
                chosen = available.pop(rng.choice(len(available), p=scores / scores.sum()))
        else:
            raise ValueError(f"Unknown policy {policy}")
        revealed.add(chosen)
        spent += auditor.cost_per_slide
        for cell in auditor.slide_catalog[chosen]["cells"]:
            if cell in rev_slides:
                rev_slides[cell] += 1
        rows.append({"step": step, "budget_axis": step * auditor.cost_per_slide, "actual_budget_spent": spent, "acquired_slide": chosen, "pool_exhausted": False})
    return pd.DataFrame(rows)


def run_trajectory(
    *, auditor: BudgetedAuditor, policy: str, seed: int, horizon: int, initial_revealed: set[str],
    target: dict[tuple[str, int], float], cells: list[tuple[str, int]], contributions: dict[str, dict[str, dict[str, float | int]]],
    totals: dict[str, dict[str, int]], true_primary: float, true_sensitivity: float,
) -> pd.DataFrame:
    # The policy call occurs before any use of `contributions`, which contains correctness.
    policy_history = metadata_policy_trajectory(auditor, policy, seed, horizon, initial_revealed)
    revealed = set(initial_revealed)
    state = apply_slides(revealed, contributions, cells)
    evaluated_rows: list[dict[str, Any]] = []
    for _, row in policy_history.iterrows():
        acquired = row["acquired_slide"]
        if pd.notna(acquired):
            acquired = str(acquired)
            if acquired not in revealed:
                revealed.add(acquired)
                add_slide_to_state(state, acquired, contributions)
        missing_mass = sum(target[(center, label)] for center, label in cells if int(state[cell_id(center, label)]["slides"]) == 0)
        primary_width, sensitivity_width = direct_widths(target, cells, totals, state)
        # Route the first and final state of every actual trajectory through the shared engine.
        # Intermediate values use its algebraic expansion on the same metadata counts so the full
        # enumeration remains tractable on CPU; all extreme-completion checks still run per step.
        if int(row["step"]) in (0, horizon):
            shared_primary, shared_sensitivity = finite_widths_from_revealed(target=target, cells=cells, totals=totals, revealed=state)
            if not np.isclose(primary_width, shared_primary, atol=1e-10) or not np.isclose(sensitivity_width, shared_sensitivity, atol=1e-10):
                raise AssertionError("direct finite-reference width diverged from the shared engine")
        # Bounds are evaluated only after selection.  The exact truth is never handed to the policy.
        string_target = {cell_id(c, y): q for (c, y), q in target.items()}
        universe = [cell_id(c, y) for c, y in cells]
        low_primary = sum(string_target[key] * float(state[key]["slide_sum"]) / totals[key]["slides"] for key in universe)
        high_primary = low_primary + primary_width
        low_sensitivity = sum(string_target[key] * float(state[key]["successes"]) / totals[key]["patches"] for key in universe)
        high_sensitivity = low_sensitivity + sensitivity_width
        if not (low_primary - 1e-10 <= true_primary <= high_primary + 1e-10):
            raise AssertionError("primary reference truth is outside an extreme completion bound")
        if not (low_sensitivity - 1e-10 <= true_sensitivity <= high_sensitivity + 1e-10):
            raise AssertionError("sensitivity reference truth is outside an extreme completion bound")
        output = row.to_dict()
        output.update({
            "finite_reference_width_primary_shared": primary_width,
            "finite_reference_width_sensitivity_shared": sensitivity_width,
            "finite_reference_lower_primary": low_primary,
            "finite_reference_upper_primary": high_primary,
            "finite_reference_lower_sensitivity": low_sensitivity,
            "finite_reference_upper_sensitivity": high_sensitivity,
            "n_revealed_slides": len(revealed),
            "empirical_missing_cell_mass": float(missing_mass),
            "full_support_achieved": bool(np.isclose(missing_mass, 0.0)),
        })
        evaluated_rows.append(output)
    return pd.DataFrame(evaluated_rows)


def validate_revealed_contract(reference_metadata: pd.DataFrame, outcomes: pd.DataFrame, target: dict[tuple[str, int], float], revealed: set[str]) -> None:
    string_target = {cell_id(c, y): q for (c, y), q in target.items()}
    result = compute_finite_reference_bounds(
        reference_metadata=reference_metadata,
        revealed_outcomes=outcomes[outcomes["slide_id"].astype(str).isin(revealed)][["slide_id", "patch_id", "correct"]],
        target_q=string_target,
        revealed_slide_ids=revealed,
    )
    if result["primary_slide_equal"]["status"] != "ASSESSED":
        raise AssertionError(f"revealed-outcome validation failed: {result}")


def run(config_path: Path, output_dir: Path, smoke: bool = False, mask_offset: int = 0, mask_limit: int | None = None) -> None:
    config = json.loads(config_path.read_text())
    input_path = REPO_ROOT / config["input_predictions"]
    if not input_path.exists():
        raise FileNotFoundError(f"frozen reference predictions missing: {input_path}; no fallback is permitted")
    output_dir.mkdir(parents=True, exist_ok=False)
    df = pd.read_parquet(input_path).copy()
    required = {"slide_id", "patch_id", "center", "label", "correct"}
    if missing := required - set(df.columns):
        raise ValueError(f"input lacks required columns: {sorted(missing)}")
    if df[["slide_id", "patch_id"]].duplicated().any():
        raise ValueError("reference input has duplicate explicit sample IDs")
    if not set(df["correct"].unique()).issubset({0, 1}):
        raise ValueError("reference correctness must be binary")
    df["center"] = df["center"].astype(str)
    df["label"] = df["label"].astype(int)
    df["slide_id"] = df["slide_id"].astype(str)
    df["cell"] = [cell_id(c, y) for c, y in zip(df["center"], df["label"])]
    cells = [(center, label) for center in sorted(df["center"].unique()) for label in sorted(df["label"].unique())]
    targets = target_definitions(df)
    contributions, totals = build_slide_contributions(df, cells)
    reference_metadata = df[["cell", "slide_id", "patch_id"]].copy()
    outcomes = df[["slide_id", "patch_id", "correct"]].copy()
    slide_meta = df[["slide_id", "center", "label"]].rename(columns={"center": "domain"})
    target_auditors = {
        target_name: BudgetedAuditor(target_q=target, slide_metadata=slide_meta, slide_id_col="slide_id", domain_col="domain", label_col="label")
        for target_name, target in targets.items()
    }
    truths = {name: truth_by_weighting(df, target) for name, target in targets.items()}
    # Validate explicit item IDs and outcome coverage before the loops.  Per-trajectory endpoint
    # calls below then exercise the shared arithmetic with each actual revealed state.
    for target in targets.values():
        validate_revealed_contract(reference_metadata, outcomes, target, set(df["slide_id"].unique()))
    full_masks = []
    for family in config["mask_families"]:
        k = int(family["masked_cell_count"])
        combinations = list(itertools.combinations(cells, k))
        if smoke:
            combinations = combinations[:1]
        for ordinal, mask in enumerate(combinations):
            full_masks.append({"mask_id": f"k{k}_{ordinal:03d}", "mask_size": k, "masked_cells": mask, "selection": family["selection"]})
        if smoke:
            break
    if mask_offset < 0 or (mask_limit is not None and mask_limit <= 0):
        raise ValueError("mask_offset must be non-negative and mask_limit must be positive")
    full_masks = full_masks[mask_offset:] if mask_limit is None else full_masks[mask_offset: mask_offset + mask_limit]
    if not full_masks:
        raise ValueError("selected mask range is empty")
    seeds = config["policy_seeds"][:2] if smoke else config["policy_seeds"]
    horizon = int(config["plotting_horizon_slides"])
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        git_commit = "UNKNOWN"
    effective = {
        "config_sha256": sha256(config_path), "input_predictions_sha256": sha256(input_path),
        "input_predictions": str(input_path), "git_commit": git_commit, "smoke": smoke,
        "n_masks": len(full_masks), "mask_offset": mask_offset, "mask_limit": mask_limit,
        "n_policy_seeds": len(seeds), "plotting_horizon_slides": horizon,
        "selection_contract": "BudgetedAuditor receives metadata only; outcomes are joined only after each policy trajectory returns.",
        "start_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    (output_dir / "effective_config.json").write_text(json.dumps(effective, indent=2) + "\n")
    (output_dir / "frozen_protocol_config.json").write_text(json.dumps(config, indent=2) + "\n")
    mask_rows = []
    trajectories: list[pd.DataFrame] = []
    t0 = time.perf_counter()
    # One exact regression check per target/policy/chunk validates that the optimized metadata
    # selector has not changed the frozen v4 policy definitions.
    validation_initial: set[str] | None = None
    for mask_rec in full_masks:
        masked_cells = set(mask_rec["masked_cells"])
        hidden_slides = set(df[df.apply(lambda r: (r["center"], int(r["label"])) in masked_cells, axis=1)]["slide_id"])
        initial_revealed = set(df["slide_id"].unique()) - hidden_slides
        if validation_initial is None:
            validation_initial = initial_revealed
            for target_name, auditor in target_auditors.items():
                for policy in config["policies"]:
                    old = auditor.run_policy(policy=policy, max_budget=horizon, initial_revealed_slides=sorted(initial_revealed), seed=int(seeds[0]))
                    new = metadata_policy_trajectory(auditor, policy, int(seeds[0]), horizon, initial_revealed)
                    if old["acquired_slide"].fillna("__NONE__").tolist() != new["acquired_slide"].fillna("__NONE__").tolist():
                        raise AssertionError(f"optimized selector differs from v4 policy: {target_name}/{policy}")
        mask_rows.append({
            "mask_id": mask_rec["mask_id"], "mask_size": mask_rec["mask_size"],
            "masked_cells_json": json.dumps([cell_id(c, y) for c, y in mask_rec["masked_cells"]]),
            "selection": mask_rec["selection"], "initial_hidden_slides": len(hidden_slides),
            "initial_revealed_slides": len(initial_revealed),
        })
        for target_name, target in targets.items():
            true_primary, true_sensitivity = truths[target_name]
            for policy in config["policies"]:
                for seed in seeds:
                    hist = run_trajectory(
                        auditor=target_auditors[target_name], policy=policy, seed=int(seed), horizon=horizon,
                        initial_revealed=initial_revealed, target=target, cells=cells, contributions=contributions,
                        totals=totals, true_primary=true_primary, true_sensitivity=true_sensitivity,
                    )
                    hist["mask_id"] = mask_rec["mask_id"]
                    hist["mask_size"] = mask_rec["mask_size"]
                    hist["target"] = target_name
                    hist["policy"] = policy
                    hist["policy_seed"] = int(seed)
                    hist["reference_truth_primary"] = true_primary
                    hist["reference_truth_sensitivity"] = true_sensitivity
                    trajectories.append(hist)
    trajectory = pd.concat(trajectories, ignore_index=True)
    mask_df = pd.DataFrame(mask_rows)
    trajectory.to_csv(output_dir / "per_run_trajectories.csv", index=False)
    mask_df.to_csv(output_dir / "mask_family.csv", index=False)
    summary = trajectory.groupby(["mask_id", "mask_size", "target", "policy"], as_index=False).agg(
        n_seeds=("policy_seed", "nunique"), initial_width_primary=("finite_reference_width_primary_shared", lambda x: float(x.iloc[0])),
        final_width_primary=("finite_reference_width_primary_shared", "mean"),
        initial_missing_mass=("empirical_missing_cell_mass", lambda x: float(x.iloc[0])),
        final_missing_mass=("empirical_missing_cell_mass", "mean"), actual_spend_final=("actual_budget_spent", "mean"),
        pool_exhausted_any=("pool_exhausted", "max"),
    )
    au_rows = []
    threshold_rows = []
    for keys, group in trajectory.groupby(["mask_id", "mask_size", "target", "policy", "policy_seed"]):
        mask_id, mask_size, target_name, policy, seed = keys
        for metric, weighting in [
            ("finite_reference_width_primary_shared", "slide_equal_primary"),
            ("finite_reference_width_sensitivity_shared", "patch_weighted_sensitivity"),
        ]:
            au_rows.append({"mask_id": mask_id, "mask_size": mask_size, "target": target_name, "policy": policy, "policy_seed": seed, "weighting": weighting, "auwbc": compute_auwbc(group, max_budget=horizon, metric=metric)})
            for threshold in [0.50, 0.25, 0.10, 0.00]:
                budget, censored = first_threshold(group, metric, threshold)
                threshold_rows.append({"mask_id": mask_id, "mask_size": mask_size, "target": target_name, "policy": policy, "policy_seed": seed, "weighting": weighting, "threshold": threshold, "budget_if_achieved": budget, "censored": censored, "plotting_horizon": horizon, "actual_final_spend": float(group.iloc[-1]["actual_budget_spent"])})
    au = pd.DataFrame(au_rows)
    thresholds = pd.DataFrame(threshold_rows)
    au.to_csv(output_dir / "per_run_auwbc.csv", index=False)
    thresholds.to_csv(output_dir / "thresholds_and_censoring.csv", index=False)
    aggregate = au.groupby(["mask_size", "target", "policy", "weighting"], as_index=False).agg(
        n_mask_seed_runs=("auwbc", "size"), mean_auwbc=("auwbc", "mean"), std_auwbc=("auwbc", "std")
    )
    aggregate.to_csv(output_dir / "aggregate_summary.csv", index=False)
    paired_rows = []
    for weighting in au["weighting"].unique():
        current = au[au["weighting"] == weighting]
        piv = current.pivot(index=["mask_id", "mask_size", "target", "policy_seed"], columns="policy", values="auwbc").reset_index()
        for baseline in ["uniform_groups", "uniform_cells", "missing_cell_prioritized"]:
            if baseline not in piv or "target_weighted" not in piv:
                continue
            diff = piv["target_weighted"] - piv[baseline]
            for size in sorted(piv["mask_size"].unique()):
                use = piv["mask_size"] == size
                paired_rows.append({"weighting": weighting, "mask_size": size, "comparison": f"target_weighted_minus_{baseline}", "n_paired_mask_seed_runs": int(use.sum()), "mean_auwbc_difference": float(diff[use].mean()), "std_auwbc_difference": float(diff[use].std())})
    pd.DataFrame(paired_rows).to_csv(output_dir / "paired_comparisons.csv", index=False)
    figure_data = trajectory.groupby(["mask_size", "target", "policy", "step"], as_index=False).agg(
        mean_primary_width=("finite_reference_width_primary_shared", "mean"),
        mean_sensitivity_width=("finite_reference_width_sensitivity_shared", "mean"),
        mean_missing_mass=("empirical_missing_cell_mass", "mean"),
        mean_actual_spend=("actual_budget_spent", "mean"),
    )
    figure_data.to_csv(output_dir / "figure_data.csv", index=False)
    summary.to_csv(output_dir / "per_mask_summary.csv", index=False)
    effective["elapsed_seconds"] = time.perf_counter() - t0
    effective["end_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    effective["selection_invariance_check"] = "PASS: policy path has no correctness argument; metadata-only outputs are evaluated before outcomes are joined."
    (output_dir / "effective_config.json").write_text(json.dumps(effective, indent=2) + "\n")
    print(json.dumps({"output_dir": str(output_dir), "rows": len(trajectory), "masks": len(mask_df), "elapsed_seconds": effective["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="first mask, two frozen seeds; writes a separate output directory")
    parser.add_argument("--mask-offset", type=int, default=0, help="metadata-ordered mask offset; permits bounded runtime chunks without changing the frozen mask family")
    parser.add_argument("--mask-limit", type=int, default=None, help="number of consecutive metadata-ordered masks to execute")
    args = parser.parse_args()
    run(args.config.resolve(), args.output_dir.resolve(), smoke=args.smoke, mask_offset=args.mask_offset, mask_limit=args.mask_limit)
