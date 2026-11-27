"""W2: regenerate target_sensitivity.csv with the generic (not single-label-assuming) Q
construction in bounds_engine.py, fixing R10 (hard-coded 1/n_labels and mass_restr=1.0) and R19
(NOT_DEFINED must survive, never a numeric zero-width interval) for both lung (K=2, in fact
single-label sites) and kidney (K=3, where R09's any-pair vs all-label distinction matters).

Writes results/revision_v3/target_sensitivity.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from audit_metadata import TASKS, load_task  # noqa: E402
from bounds_engine import (  # noqa: E402
    q_alpha,
    q_obs,
    q_restricted,
    q_siteweighted,
    q_uniform,
    support_levels,
)

SPLIT_ROOT = ROOT / "Meta_Ours" / "w8yi_suite" / "common" / "splits"


def omega(target: dict, observed_cells: set) -> float:
    return sum(w for c, w in target.items() if c not in observed_cells)


def main() -> None:
    rows = []
    for task, cohorts in TASKS.items():
        frame = load_task(str(SPLIT_ROOT), cohorts, 0)
        frame = frame.copy()
        frame["domain"] = frame.tss.astype(str)
        label_universe = sorted(frame.label.unique())
        levels = support_levels(frame, label_universe)
        observed_cells = set(
            map(tuple, frame[["domain", "label"]].drop_duplicates().to_numpy())
        )
        observed_cells = {(str(d), int(y)) for d, y in observed_cells}

        for name, target in (
            ("Q_obs", q_obs(frame)),
            ("Q_uniform", q_uniform(frame, label_universe)),
            ("Q_siteweighted", q_siteweighted(frame, label_universe)),
        ):
            w = omega(target, observed_cells)
            rows.append({
                "task": task, "target_name": name, "n_domains": len(levels["domains"]),
                "n_labels": len(label_universe), "target_mass_observed": 1.0 - w, "omega": w,
                "status": "DEFINED",
                "note": "",
            })

        restricted, diag = q_restricted(frame, label_universe)
        rows.append({
            "task": task, "target_name": "Q_restricted", "n_domains": diag["n_qualifying_domains"],
            "n_labels": len(label_universe),
            "target_mass_observed": 1.0 if restricted is not None else float("nan"),
            "omega": 0.0 if restricted is not None else float("nan"),
            "status": diag["status"],
            "note": (
                f"retained_patient_mass_fraction={diag.get('retained_patient_mass_fraction'):.4f}"
                if restricted is not None else
                f"NOT_DEFINED: 0 of {diag['n_total_domains']} domains have all "
                f"{len(label_universe)} labels (all-label support, not any-pair)."
            ),
        })

        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            target = q_alpha(frame, alpha, label_universe)
            w = omega(target, observed_cells)
            rows.append({
                "task": task, "target_name": f"Q_alpha_{alpha}", "n_domains": len(levels["domains"]),
                "n_labels": len(label_universe), "target_mass_observed": 1.0 - w, "omega": w,
                "status": "DEFINED",
                "note": f"alpha={alpha}; identity check omega=alpha*omega_uniform",
            })

        rows.append({
            "task": task, "target_name": "SUPPORT_DIAGNOSTIC", "n_domains": len(levels["domains"]),
            "n_labels": len(label_universe), "target_mass_observed": float("nan"),
            "omega": float("nan"), "status": "INFO",
            "note": (
                f"all_label_domains={len(levels['all_label_domains'])}, "
                f"any_pair_domains={len(levels['any_pair_domains'])} "
                f"(R09: these differ for K>2 -- kidney has {len(levels['any_pair_domains'])} "
                "any-pair domains but only "
                f"{len(levels['all_label_domains'])} all-label domains)"
                if task == "kidney" else
                f"all_label_domains={len(levels['all_label_domains'])} "
                "(K=2 so any-pair == all-label here)"
            ),
        })

    out = pd.DataFrame(rows)
    dest = SC / "results" / "revision_v3" / "target_sensitivity.csv"
    out.to_csv(dest, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
