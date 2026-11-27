"""Report tie-aware policy minima for the fixed E8 design conditions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit(path: Path, atol: float = 1e-12) -> tuple[pd.DataFrame, dict]:
    data = pd.read_csv(path)
    required = {"mask_size", "target", "weighting", "policy", "mean_auwbc"}
    if missing := required.difference(data.columns):
        raise ValueError(f"missing columns: {sorted(missing)}")
    rows = []
    keys = ["mask_size", "target", "weighting"]
    for condition, group in data.groupby(keys, sort=True):
        minimum = float(group.mean_auwbc.min())
        tied = sorted(group.loc[np.isclose(group.mean_auwbc, minimum, rtol=0, atol=atol), "policy"])
        rows.append({
            **dict(zip(keys, condition)),
            "minimum_mean_auwbc": minimum,
            "n_tied_minimum": len(tied),
            "minimum_policies": ";".join(tied),
            "missing_first_is_minimum": "missing_cell_prioritized" in tied,
            "missing_first_is_unique_minimum": tied == ["missing_cell_prioritized"],
        })
    frame = pd.DataFrame(rows)
    summary = {
        "n_conditions": int(len(frame)),
        "missing_first_minimum_conditions": int(frame.missing_first_is_minimum.sum()),
        "missing_first_unique_minimum_conditions": int(frame.missing_first_is_unique_minimum.sum()),
        "tied_conditions": int((frame.n_tied_minimum > 1).sum()),
        "tie_rule": f"absolute tolerance {atol:g}",
        "interpretation": "descriptive fixed-design comparison; no independent-cohort inference",
    }
    return frame, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", default="soict_siteconfound/results/revision_v5/e8_final_verified/aggregate_summary.csv")
    parser.add_argument("--out-dir", default="soict_siteconfound/results/revision_v6")
    args = parser.parse_args()
    frame, summary = audit(Path(args.aggregate))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "e8_policy_tie_audit.csv", index=False)
    (out / "e8_policy_tie_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
