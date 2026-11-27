"""Stress-test CABV under missing, noisy, merged and fragmented site metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .audit_metadata import load_task
    from .identifiability_certificate import support_certificate
except ImportError:  # pragma: no cover
    from audit_metadata import load_task
    from identifiability_certificate import support_certificate


def corrupt(frame, mode, rate, rng):
    out = frame.copy()
    if rate == 0:
        return out
    if mode == "mcar_missing":
        keep = rng.random(len(out)) >= rate
        return out[keep].copy()
    if mode == "label_dependent_missing":
        high_label = out.label == out.label.max()
        drop_probability = np.where(high_label, rate, rate / 4)
        return out[rng.random(len(out)) >= drop_probability].copy()
    if mode == "random_site_noise":
        mask = rng.random(len(out)) < rate
        out.loc[mask, "tss"] = rng.choice(out.tss.unique(), mask.sum())
        return out
    if mode == "site_merge":
        sites = out.tss.unique().copy(); rng.shuffle(sites)
        n_pairs = min(len(sites) // 2, int(np.ceil(rate * len(sites) / 2)))
        mapping = {}
        for index in range(n_pairs):
            left, right = sites[2 * index:2 * index + 2]
            mapping[left] = mapping[right] = f"merged-{index}"
        out["tss"] = out.tss.map(lambda value: mapping.get(value, value))
        return out
    if mode == "site_fragmentation":
        mask = rng.random(len(out)) < rate
        suffix = rng.integers(0, 2, mask.sum()).astype(str)
        out.loc[mask, "tss"] = out.loc[mask, "tss"].astype(str) + "-fragment-" + suffix
        return out
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", default="Meta_Ours/w8yi_suite/common/splits")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out-dir", default="soict_siteconfound/results/metadata_stress")
    args = ap.parse_args()
    tasks = {"lung": ["TCGA-LUAD", "TCGA-LUSC"],
             "kidney": ["TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP"]}
    rows = []
    for task, cohorts in tasks.items():
        base = load_task(args.split_root, cohorts, 0)
        for mode in ("mcar_missing", "label_dependent_missing", "random_site_noise",
                     "site_merge", "site_fragmentation"):
            for rate in (0.0, 0.01, 0.05, 0.10, 0.20, 0.40):
                for repetition in range(args.reps):
                    rng = np.random.default_rng(20260902 + repetition)
                    changed = corrupt(base, mode, rate, rng)
                    report = support_certificate(changed)
                    rows.append({
                        "task": task, "mode": mode, "rate": rate,
                        "repetition": repetition, "n_observations": len(changed),
                        "n_sites": report["n_sites"],
                        "positivity_coverage": report["positivity_coverage"],
                        "normalized_site_label_information": report[
                            "normalized_site_label_information"
                        ],
                        "full_target_support_complete": report[
                            "full_site_label_target_support_complete"
                        ],
                        "effective_5_coverage": report[
                            "effective_support_by_min_patients_per_cell"
                        ]["5"]["positivity_coverage"],
                    })
    runs = pd.DataFrame(rows)
    output = Path(args.out_dir); output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output / "stress_runs.csv", index=False)
    summary = (runs.groupby(["task", "mode", "rate"]).agg(
        n=("repetition", "size"),
        mean_positivity_coverage=("positivity_coverage", "mean"),
        mean_effective_5_coverage=("effective_5_coverage", "mean"),
        mean_normalized_information=("normalized_site_label_information", "mean"),
        false_full_support_rate=("full_target_support_complete", "mean"),
    ).reset_index())
    summary.to_csv(output / "stress_summary.csv", index=False)
    headline = summary[summary.rate.isin([0.0, 0.1, 0.4])].to_dict(orient="records")
    with open(output / "headline.json", "w") as stream:
        json.dump(headline, stream, indent=2)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
