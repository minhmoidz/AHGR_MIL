"""
E8: Target Sensitivity and Budgeted Audit Runner (Revision v4 Round 2).

Addresses F1 & F2:
1. Uses updated BudgetedAuditor from budgeted_audit.py:
   - Evaluates on round 2 external_predictions.parquet.
   - Separates empirical_missing_cell_mass from finite_reference_uncertainty_width.
   - Transparently reports censoring without imputing max_budget.
   - Evaluates distinct policies: uniform_groups, uniform_cells, missing_cell_prioritized, target_weighted.
2. Target sensitivity frontier:
   - Evaluates domain_restricted_balanced_target vs available_cell_renormalized_target.
   - Saves to results/revision_v4_round2/.
"""

import os
import sys
import json
import argparse
import datetime
import subprocess
from pathlib import Path

repo_root = str(Path(__file__).resolve().parents[2])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import numpy as np
import pandas as pd
from soict_siteconfound.revision_v4.budgeted_audit import (
    evaluate_target_sensitivity,
    BudgetedAuditor,
    compute_auwbc
)

# Round-4 (H3): module-level constants kept only as defaults for direct-import callers; the CLI
# entrypoint below always passes explicit --output-dir/--input-dir so a rerun cannot silently
# read round-3 predictions while claiming to be a fresh round.
OUTPUT_DIR = "soict_siteconfound/results/revision_v4_round3"
PRED_PATH = os.path.join(OUTPUT_DIR, "external_predictions.parquet")


def run_e8_round3_pipeline(output_dir: str = OUTPUT_DIR, input_dir: str | None = None,
                            n_seeds: int = 10, max_budget: int = 10):
    OUTPUT_DIR = output_dir
    input_dir = input_dir or output_dir
    PRED_PATH = os.path.join(input_dir, "external_predictions.parquet")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(PRED_PATH):
        raise FileNotFoundError(
            f"E6 predictions not found at {PRED_PATH}. Run E6 first with a matching "
            f"--output-dir, or pass --input-dir explicitly; this script does not fall back to "
            f"any other round's directory."
        )

    df_ref = pd.read_parquet(PRED_PATH)
    all_centers = sorted(df_ref["center"].unique())
    all_cells = [(c, l) for c in all_centers for l in [0, 1]]
    target_q = {c: 1.0 / len(all_cells) for c in all_cells}

    # 1. Target Sensitivity Frontier
    frontier_rows = []
    for k in range(1, len(all_cells) + 1):
        obs_cells = all_cells[:k]
        res = evaluate_target_sensitivity(
            target_q=target_q,
            observed_cells=obs_cells,
            required_labels=[0, 1]
        )
        frontier_rows.append({
            "num_observed_cells": k,
            "domain_restricted_status": res["status"],
            "retained_domains_count": res["retained_domains_count"],
            "retained_domain_mass": round(res["retained_domain_mass"], 4),
            "retained_cell_mass": round(res["retained_cell_mass"], 4),
            "missing_cell_mass": round(res["missing_cell_mass"], 4),
        })

    df_frontier = pd.DataFrame(frontier_rows)
    frontier_path = os.path.join(OUTPUT_DIR, "target_frontier.csv")
    df_frontier.to_csv(frontier_path, index=False)
    print(f"Saved target sensitivity frontier to {frontier_path}")

    # 2. Budgeted Audit Simulation (F1, F2, G3)
    slide_meta = df_ref[["slide_id", "center", "label"]].rename(columns={"center": "domain"})

    missing_cells = all_cells[:2]
    slides_with_missing = set(slide_meta[slide_meta.apply(lambda r: (r["domain"], r["label"]) in missing_cells, axis=1)]["slide_id"])
    initial_revealed = [s for s in slide_meta["slide_id"].unique() if s not in slides_with_missing]

    auditor = BudgetedAuditor(
        target_q=target_q,
        slide_metadata=slide_meta,
        slide_id_col="slide_id",
        domain_col="domain",
        label_col="label"
    )

    policies = ["uniform_groups", "uniform_cells", "missing_cell_prioritized", "target_weighted"]

    # Round-4 (H3) fix: the protocol freeze must be written BEFORE the acquisition loop runs, not
    # after -- a config "frozen" only once results already exist is a retrospective description,
    # not a prospective freeze, and cannot be trusted to have not been adjusted post-hoc. This
    # freeze governs Q, weighting, masks, seeds, policies, budget and censoring for this run.
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_commit = "UNKNOWN_NOT_A_GIT_REPO_OR_GIT_UNAVAILABLE"
    protocol = {
        "frozen_before_run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": git_commit,
        "dataset": "PathoROB-Camelyon (Reference Partition, 28 slides)",
        "initial_missing_cells": [f"({c}, {l})" for c, l in missing_cells],
        "initial_missing_mass": 0.20,
        "max_budget": max_budget,
        "n_seeds": n_seeds,
        "policies": policies,
        "primary_metric": "finite_reference_uncertainty_width_primary (slide-equal)",
        "sensitivity_metric": "finite_reference_uncertainty_width_sensitivity (patch-weighted)",
        "secondary_diagnostic": "empirical_missing_cell_mass",
        "policy_designation": {
            "target_weighted": "heuristic metadata-driven selection without optimality claims",
            "missing_cell_prioritized": "support-aware baseline prioritizing zero-slide cells",
            "uniform_cells": "uniform selection over incomplete cells",
            "uniform_groups": "uniform random slide selection",
        },
        "censoring_rule": "no imputation of max_budget on censored runs; report success rate at budget threshold",
        "retrospective_amendment_note": (
            "Round 3's protocol file of the same shape was written AFTER the acquisition loop "
            "completed, using the same policy/seed/budget choices already run -- a retrospective "
            "description, not a prospective freeze. This round-4 run writes this file BEFORE "
            "calling auditor.run_policy for the first time, using the same policy/seed/budget "
            "values as round 3 (unchanged, no result-dependent adjustment). No result-influenced "
            "choice from round 3 or earlier is silently backdated as if it had been frozen first."
        ),
    }
    with open(os.path.join(OUTPUT_DIR, "protocol_frozen.json"), "w") as f:
        json.dump(protocol, f, indent=2)
    print(f"Protocol frozen BEFORE running acquisition policies: {os.path.join(OUTPUT_DIR, 'protocol_frozen.json')}")

    all_histories = []
    summary_rows = []

    for policy in policies:
        auwbc_prim_list = []
        auwbc_sens_list = []
        auwbc_miss_list = []
        full_support_achieved_count = 0
        completion_budgets_support = []

        for s in range(n_seeds):
            df_h = auditor.run_policy(
                policy=policy,
                max_budget=max_budget,
                initial_revealed_slides=initial_revealed,
                seed=20260906 + s
            )
            df_h["seed"] = s
            all_histories.append(df_h)

            auwbc_prim = compute_auwbc(df_h, max_budget=max_budget, metric="finite_reference_uncertainty_width_primary")
            auwbc_sens = compute_auwbc(df_h, max_budget=max_budget, metric="finite_reference_uncertainty_width_sensitivity")
            auwbc_miss = compute_auwbc(df_h, max_budget=max_budget, metric="empirical_missing_cell_mass")

            auwbc_prim_list.append(auwbc_prim)
            auwbc_sens_list.append(auwbc_sens)
            auwbc_miss_list.append(auwbc_miss)

            # Check support completion without censoring imputation
            supp_step = df_h[df_h["full_support_achieved"]]["step"].min()
            if not np.isnan(supp_step):
                full_support_achieved_count += 1
                completion_budgets_support.append(float(supp_step))
            else:
                completion_budgets_support.append(None)

        completed_supp = [b for b in completion_budgets_support if b is not None]
        mean_budget_supp = round(float(np.mean(completed_supp)), 2) if completed_supp else None
        censored_count = n_seeds - full_support_achieved_count

        summary_rows.append({
            "policy": policy,
            "mean_auwbc_primary_slide_equal": round(float(np.mean(auwbc_prim_list)), 4),
            "std_auwbc_primary_slide_equal": round(float(np.std(auwbc_prim_list)), 4),
            "mean_auwbc_sensitivity_patch_weighted": round(float(np.mean(auwbc_sens_list)), 4),
            "std_auwbc_sensitivity_patch_weighted": round(float(np.std(auwbc_sens_list)), 4),
            "mean_auwbc_empirical_missingness": round(float(np.mean(auwbc_miss_list)), 4),
            "full_support_success_rate_at_budget10": round(full_support_achieved_count / n_seeds, 2),
            "mean_budget_for_completed_support_runs": mean_budget_supp,
            "censored_runs_count": censored_count,
            "n_seeds": n_seeds,
            "max_budget": max_budget,
        })

    df_all_hist = pd.concat(all_histories, ignore_index=True)
    df_all_hist.to_csv(os.path.join(OUTPUT_DIR, "acquisition_results.csv"), index=False)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "acquisition_summary.csv"), index=False)
    print("Budgeted Audit Summary:")
    print(df_summary)

    print(f"Saved budgeted audit outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="E8 target-sensitivity and budgeted-audit runner")
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--input-dir", default=None,
                     help="Directory holding external_predictions.parquet from E6. Defaults to "
                          "--output-dir; never falls back to any other round's directory.")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--max-budget", type=int, default=10)
    args = ap.parse_args()
    print(f"[E8] output_dir={args.output_dir} input_dir={args.input_dir or args.output_dir}")
    run_e8_round3_pipeline(
        output_dir=args.output_dir, input_dir=args.input_dir,
        n_seeds=args.n_seeds, max_budget=args.max_budget,
    )
