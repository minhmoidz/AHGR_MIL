"""Render a Phase-2A run under the interpretation table declared in PHASE2A_PROTOCOL.md section 7.

    python soict_siteconfound/phase2a_report.py results/phase2a/confirm

The script reads what the driver wrote and prints it. It applies the pre-declared labels;
it chooses nothing and it never upgrades a label (non-dominated stays non-dominated).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ("coincides", "non_dominated_and_distinct", "dominated", "strict_improvement")


def main(stem: Path) -> None:
    report = json.loads(Path(f"{stem}_report.json").read_text())
    frame = pd.read_csv(f"{stem}_aggregated.csv.gz")

    print(f"protocol   : {report['protocol']}")
    print(f"config     : {report['config_sha256']}")
    print(f"seeds      : L1 {report['seeds']['L1']}, L2 {report['seeds']['L2']}")
    print(f"conditions : {report['n_conditions']}   rows: {report['n_rows']}")
    cost = report["cost"]
    print(f"cost       : {cost['process_cpu_seconds']} s CPU "
          f"({cost['process_cpu_seconds'] / 3600:.3f} CPU-hours), "
          f"{cost['max_rss_mb']} MB peak RSS")

    h1 = report["h1_identity_check"]
    print(f"\nH1 (identity, fixed omega): {h1['mismatches']} mismatches in "
          f"{h1['comparisons']} comparisons -- {h1['verdict']}")
    print("     A verification line, not evidence for the method.")

    print("\nH2 (varying omega): operating point of the adaptive rule against the "
          "fixed-threshold frontier")
    for metric in ("classification_violation_given_decided", "classification_unconditional_violation"):
        counts = Counter(block[metric].get("label", block[metric]["status"])
                         for block in report["h2"].values())
        print(f"  {metric}:")
        for label in LABELS:
            print(f"      {label:<28} {counts.get(label, 0):>3}")
        if counts.get("unavailable"):
            print(f"      {'unavailable (NA, nothing decided)':<28} {counts['unavailable']:>3}")

    print("\n  Reading rule: 'non-dominated' includes points lying ON the frontier. Only "
          "'non_dominated_and_distinct'\n  or 'strict_improvement' supports the sentence that "
          "no fixed threshold reaches this point.")

    print("\nBest in family (hindsight t*, primary objective = expected regret at c = 0.5)")
    print(f"  {'condition':<34} {'t*':<22} {'regret t*':>10} {'regret adaptive':>16}  secondary")
    for key, block in sorted(report["h2"].items()):
        bif = block["best_in_family"]
        if bif.get("status") == "unavailable":
            print(f"  {key:<34} NA")
            continue
        print(f"  {key:<34} {bif['primary_rule']:<22} {bif['primary_regret']:>10.5f} "
              f"{bif['support_aware_regret']:>16.5f}  {bif['secondary_status'][:40]}")
    print("  t* is chosen in hindsight on this run's evaluation data: it is a generous "
          "baseline, not a deployable policy.")

    decided = frame[frame["rule"].isin(["support_aware", "standardized_delta", "pooled",
                                        "marginal_subtraction"])]
    print("\nNA discipline (conditional metrics, all rules x conditions)")
    for metric in ("violation_rate_given_decided", "unresolved_rate_given_gap_above_delta"):
        col = f"{metric}_status"
        if col not in decided:
            continue
        counts = Counter(decided[col])
        total = sum(counts.values())
        print(f"  {metric}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
              + f"  (of {total} rows)")

    if "unresolved_rate_given_gap_above_delta_mean" in frame:
        print("\nCost of abstention, where the oracle gap really does exceed delta")
        sub = frame[(frame["rule"] == "support_aware")
                    & frame["unresolved_rate_given_gap_above_delta_mean"].notna()]
        if len(sub):
            print(f"  support_aware unresolved rate: mean "
                  f"{sub['unresolved_rate_given_gap_above_delta_mean'].mean():.3f} over "
                  f"{len(sub)} conditions")
        print("  Reported as lost decision capacity. Calling it avoidable conservatism would "
              "require\n  exhibiting a valid tighter bound under the same information and "
              "assumptions; none is claimed.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
