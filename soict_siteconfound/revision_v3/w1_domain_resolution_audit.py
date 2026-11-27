"""W1 domain-resolution audit: D0 (raw TSS) vs D1 (GDC Source Site name).

Reads the canonical registry (via audit_metadata.load_task, same function/paths used by the
rest of the pipeline) and results/revision_v3/source_mapping.csv (built from an official GDC
TSS-code-table fetch on 2026-09-05, restricted to TSS codes actually present here).

Read-only with respect to canonical data. Writes:
  results/revision_v3/domain_resolution_audit.csv
  results/revision_v3/domain_resolution_gaps.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from audit_metadata import TASKS, load_task  # noqa: E402
from bounds_engine import pushforward_target, q_uniform, unsupported_mass  # noqa: E402

SPLIT_ROOT = ROOT / "Meta_Ours" / "w8yi_suite" / "common" / "splits"
MAPPING = pd.read_csv(SC / "results" / "revision_v3" / "source_mapping.csv", dtype=str)


def cell_support(frame: pd.DataFrame, domain_col: str) -> dict:
    """Patient-level (domain,label) support: uniform target over observed domains x labels."""
    patients = frame[["patient_id", domain_col, "label"]].drop_duplicates("patient_id")
    domains = sorted(patients[domain_col].unique())
    labels = sorted(patients.label.unique())
    n_cells = len(domains) * len(labels)
    observed = set(map(tuple, patients[[domain_col, "label"]].drop_duplicates().to_numpy()))
    n_observed = len(observed)
    omega_uniform_new = 1.0 - n_observed / n_cells if n_cells else float("nan")
    return {
        "n_domains": len(domains),
        "n_labels": len(labels),
        "n_target_cells": n_cells,
        "n_observed_cells": n_observed,
        "positivity_coverage": n_observed / n_cells if n_cells else float("nan"),
        "omega_uniform_new_target": omega_uniform_new,
        "n_patients": int(len(patients)),
    }


def pushforward_omega_d0_to_d1(frame: pd.DataFrame, tss_to_d1: dict, label_universe: list[int]) -> float:
    """omega of the D0 uniform-over-(TSS,label) target, pushed FORWARD THROUGH THE FULL D0
    TARGET GRID (not just the observed D0 cells -- see bounds_engine.pushforward_target's
    docstring for why that distinction matters) via the TSS->D1 mapping, then evaluated for
    support against the D1-resolution registry's actually-observed cells.

    R04 correction: an earlier version of this function pushed forward only the OBSERVED D0
    cells, which meant every pushed-forward cell trivially landed on an already-observed D1
    cell (same patients), so it always returned 0 regardless of the mapping -- an artifact of
    restricting to observed cells, not evidence that coarsening resolves everything. Using the
    full D0 grid (including cells with zero patients) correctly detects that a D1 domain formed
    by merging several single-label raw sites can still be missing a label that none of its
    constituent raw sites ever had (see test_bounds_engine.py's two counterexamples), while also
    correctly detecting the cases where merging label-complementary raw sites genuinely resolves
    a cell that was missing at D0.
    """
    d0_registry = frame[["patient_id", "tss", "label"]].drop_duplicates("patient_id").rename(
        columns={"tss": "domain"}
    )
    d0_target = q_uniform(d0_registry, label_universe)
    pushed = pushforward_target(d0_target, tss_to_d1)
    frame = frame.copy()
    frame["source_d1"] = frame.tss.map(tss_to_d1).fillna(frame.tss)
    observed_d1 = {
        (str(d), int(y))
        for d, y in map(
            tuple,
            frame[["patient_id", "source_d1", "label"]]
            .drop_duplicates("patient_id")[["source_d1", "label"]]
            .drop_duplicates()
            .to_numpy(),
        )
    }
    return unsupported_mass(pushed, observed_d1)


def main() -> None:
    rows = []
    gap_rows = []
    for task, cohorts in TASKS.items():
        frame = load_task(str(SPLIT_ROOT), cohorts, 0)
        frame = frame.copy()
        frame["tss"] = frame.tss.astype(str)
        task_map = MAPPING[MAPPING.task == task].set_index("tss")
        missing_tss = sorted(set(frame.tss) - set(task_map.index))
        for t in missing_tss:
            gap_rows.append({"task": task, "tss": t, "issue": "TSS present in registry but absent from source_mapping.csv"})
        frame["source_d1"] = frame.tss.map(task_map.source_site_d1_normalized)
        if frame.source_d1.isna().any():
            unresolved = sorted(frame.loc[frame.source_d1.isna(), "tss"].unique())
            for t in unresolved:
                gap_rows.append({"task": task, "tss": t, "issue": "no D1 mapping resolved"})
            frame["source_d1"] = frame.source_d1.fillna(frame.tss)

        d0 = cell_support(frame, "tss")
        d1 = cell_support(frame, "source_d1")
        tss_to_d1 = task_map.source_site_d1_normalized.to_dict()
        label_universe = sorted(frame.label.unique())
        pushforward_omega = pushforward_omega_d0_to_d1(frame, tss_to_d1, label_universe)

        non_institutional_types = ["COMMERCIAL_BIOSPECIMEN_VENDOR", "NONPROFIT_RESEARCH_CONSORTIUM"]
        n_vendor_patients = int(
            frame.merge(task_map.reset_index()[["tss", "entity_type"]], on="tss", how="left")
            .query("entity_type in @non_institutional_types")
            .patient_id.nunique()
        )

        rows.append({
            "task": task,
            "resolution": "D0_raw_TSS",
            **d0,
            "pushforward_omega_from_D0_uniform_target": None,
            "n_patients_from_non_institutional_aggregator": n_vendor_patients,
            "fraction_patients_from_non_institutional_aggregator": n_vendor_patients / d0["n_patients"],
        })
        rows.append({
            "task": task,
            "resolution": "D1_source_name",
            **d1,
            "pushforward_omega_from_D0_uniform_target": pushforward_omega,
            "n_patients_from_non_institutional_aggregator": n_vendor_patients,
            "fraction_patients_from_non_institutional_aggregator": n_vendor_patients / d0["n_patients"],
        })

    out = pd.DataFrame(rows)
    dest = SC / "results" / "revision_v3" / "domain_resolution_audit.csv"
    out.to_csv(dest, index=False)
    print(out.to_string(index=False))

    gaps = pd.DataFrame(gap_rows, columns=["task", "tss", "issue"])
    gaps_dest = SC / "results" / "revision_v3" / "domain_resolution_gaps.csv"
    gaps.to_csv(gaps_dest, index=False)
    print(f"\ngaps: {len(gaps)} rows -> {gaps_dest}")


if __name__ == "__main__":
    main()
