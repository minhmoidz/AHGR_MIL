"""W1 step 8: rerun the TSS-lookup seen/unseen case study at D1 (source-name) resolution,
alongside the existing D0 (raw TSS) result from audit_metadata.py, for direct comparison.

Read-only w.r.t. canonical splits. Writes results/revision_v3/seen_unseen_d0_vs_d1.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from audit_metadata import TASKS, load_task  # noqa: E402

SPLIT_ROOT = ROOT / "Meta_Ours" / "w8yi_suite" / "common" / "splits"
MAPPING = pd.read_csv(SC / "results" / "revision_v3" / "source_mapping.csv", dtype=str)


def lookup_fold(frame: pd.DataFrame, domain_col: str, unit: str) -> dict:
    """`frame` must already be at the row-granularity matching `unit` ('slide' = raw load_task
    output, one row per slide; 'patient' = deduplicated to one row per patient_id) -- this
    function does not dedupe itself, so the caller's choice of `unit` is explicit and auditable,
    not implicit in whatever load_task happened to return (the original version of this script
    silently operated at slide granularity, discovered as a residual issue post-review)."""
    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    mapping = train.groupby(domain_col).label.agg(lambda x: int(x.value_counts().index[0]))
    default = int(train.label.value_counts().index[0])
    pred = test[domain_col].map(mapping).fillna(default).astype(int)
    seen = test[domain_col].isin(mapping.index)
    return {
        "unit": unit,
        "n_test": int(len(test)),
        "accuracy": float(accuracy_score(test.label, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(test.label, pred)),
        "macro_f1": float(f1_score(test.label, pred, average="macro")),
        "seen_domain_fraction": float(seen.mean()),
        "n_test_domains": int(test[domain_col].nunique()),
        "n_unseen_test_domains": int(test.loc[~seen, domain_col].nunique()),
    }


def main() -> None:
    rows = []
    for task, cohorts in TASKS.items():
        task_map = MAPPING[MAPPING.task == task].set_index("tss").source_site_d1_normalized
        for fold in range(5):
            slide_frame = load_task(str(SPLIT_ROOT), cohorts, fold)
            slide_frame = slide_frame.copy()
            slide_frame["tss"] = slide_frame.tss.astype(str)
            slide_frame["source_d1"] = slide_frame.tss.map(task_map).fillna(slide_frame.tss)
            patient_frame = slide_frame.drop_duplicates("patient_id")
            for unit, frame in (("slide", slide_frame), ("patient", patient_frame)):
                for resolution, col in (("D0_raw_TSS", "tss"), ("D1_source_name", "source_d1")):
                    result = lookup_fold(frame, col, unit)
                    rows.append({"task": task, "fold": fold, "resolution": resolution, **result})

    out = pd.DataFrame(rows)
    dest = SC / "results" / "revision_v3" / "seen_unseen_d0_vs_d1.csv"
    out.to_csv(dest, index=False)
    summary = out.groupby(["task", "unit", "resolution"])[
        ["accuracy", "balanced_accuracy", "seen_domain_fraction"]
    ].mean()
    print(summary)
    print(f"\nwrote {dest}")
    print(
        "\nNote: 'slide' rows reproduce the original (pre-review) computation, which operated at "
        "slide granularity though the project's primary unit is patient-level (splits/canonical/"
        "TCGA-Lung/README.md rule 3). 'patient' rows are the protocol-correct addition."
    )


if __name__ == "__main__":
    main()
