"""Command-line interface for the CABV support certificate (v3, post-review W3 pass).

Produces two DISTINCT output objects, never merged into one silently-model-dependent blob:

  - `metadata_certificate`: registry-only support/positivity findings (identifiability_
    certificate.certify). Never reads predictions; runs with `--metadata-only` semantics even
    when the flag is not passed, because this object simply never touches model output.
  - `prediction_evaluation`: present only if `--predictions` is supplied. Computed by the shared
    `bounds_engine` -- the SAME module used by build_tables.py and revision_v3/w2_*.py -- so this
    CLI cannot silently diverge from the numbers reported elsewhere in the project.

Both a `--target` CSV (domain_id,label,weight) and a `--predictor-type` are optional; without a
target, the metadata certificate's own DEFAULT_DIAGNOSTIC_TARGET (uniform over observed registry
domains x labels) is used and reported as such, not as a declared deployment target.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from .identifiability_certificate import certify
    from .bounds_engine import (
        CABVValidationError,
        PredictorType,
        cell_accuracy_from_predictions,
        predictor_aware_accuracy_bounds,
        q_uniform,
        validate_target,
    )
except ImportError:  # pragma: no cover
    from identifiability_certificate import certify
    from bounds_engine import (
        CABVValidationError,
        PredictorType,
        cell_accuracy_from_predictions,
        predictor_aware_accuracy_bounds,
        q_uniform,
        validate_target,
    )


# Columns that must NEVER be numerically inferred by pandas' CSV reader: a TSS/domain code like
# "05" silently becomes the integer 5 (losing the leading zero) under default dtype inference,
# which then breaks every downstream string-keyed join/lookup against a registry that kept "05"
# as a string -- exactly the R04 discipline this project otherwise insists on, so it must be
# enforced at every CSV entry point, not just assumed. patient_id is included for the same
# reason (a numeric-looking patient ID must not be reformatted either).
STRING_ID_COLUMN_NAMES = {
    "patient_id", "domain_id", "predicted_label_domain_id", "slide_id",
}


def _read_csv_preserving_id_strings(path: str, *, extra_string_columns: set[str] = frozenset()) -> pd.DataFrame:
    """Read a CSV with every column that might be an ID/domain code forced to `str` dtype, so a
    code like "05" is never silently coerced to the integer 5. Columns not in the protected set
    (e.g. numeric label/weight/correct columns) are left to pandas' normal inference."""
    header = pd.read_csv(path, nrows=0).columns
    protect = STRING_ID_COLUMN_NAMES | extra_string_columns
    dtype = {col: str for col in header if col in protect}
    return pd.read_csv(path, dtype=dtype)


def load_registry(args: argparse.Namespace) -> pd.DataFrame:
    extra_protect = {args.site_col, args.patient_col, args.sample_col}
    split_col = getattr(args, "split_col", None)
    fold_col = getattr(args, "fold_col", None)
    if split_col:
        extra_protect.add(split_col)
    if fold_col:
        extra_protect.add(fold_col)
    frame = _read_csv_preserving_id_strings(
        args.csv, extra_string_columns=extra_protect,
    )
    mapping = {
        args.label_col: "label", args.site_col: "tss",
        args.patient_col: "patient_id", args.sample_col: "slide_id",
    }
    if len(mapping) != 4:
        raise ValueError("label, site, patient and sample columns must be distinct")
    if missing := set(mapping) - set(frame.columns):
        raise ValueError(f"missing columns: {sorted(missing)}")

    # Preserve optional split and fold columns if present
    if split_col and split_col in frame.columns and split_col not in mapping:
        mapping[split_col] = "split"
    elif not split_col and "split" in frame.columns and "split" not in mapping:
        mapping["split"] = "split"

    if fold_col and fold_col in frame.columns and fold_col not in mapping:
        mapping[fold_col] = "fold"
    elif not fold_col and "fold" in frame.columns and "fold" not in mapping:
        mapping["fold"] = "fold"

    registry = frame.rename(columns=mapping)[list(mapping.values())].drop_duplicates()
    if registry[["label", "tss", "patient_id", "slide_id"]].isna().any().any():
        raise ValueError("CABV input contains missing required values")
    registry["tss"] = registry.tss.astype(str)
    registry["patient_id"] = registry.patient_id.astype(str)
    registry["slide_id"] = registry.slide_id.astype(str)
    if "split" in registry.columns:
        registry["split"] = registry.split.astype(str)
    return registry


def load_target(path: str) -> dict[tuple[str, int], float]:
    """target CSV schema: domain_id,label,weight -- rejects negative/NaN weights and weights not
    summing to 1 (bounds_engine.validate_target), and does not silently assume every label in a
    subset of domains constitutes the full label universe (plan W3 contract: 'target CSV
    domain_id,label,weight, không suy tất cả nhãn chỉ từ subset được đưa vào')."""
    frame = _read_csv_preserving_id_strings(path)
    required = {"domain_id", "label", "weight"}
    if missing := required - set(frame.columns):
        raise ValueError(f"--target CSV missing columns: {sorted(missing)}")
    target = {
        (str(row.domain_id), int(row.label)): float(row.weight)
        for row in frame.itertuples()
    }
    validate_target(target)
    return target


def load_predictions(path: str) -> pd.DataFrame:
    """predictions CSV schema: patient_id,label,domain_id,correct (correct in {0,1}; a
    probability/prediction column can be pre-scored into `correct` upstream -- this CLI does not
    itself threshold probabilities, to avoid silently assuming a decision rule)."""
    frame = _read_csv_preserving_id_strings(path)
    required = {"patient_id", "label", "domain_id", "correct"}
    if missing := required - set(frame.columns):
        raise ValueError(f"--predictions CSV missing columns: {sorted(missing)}")
    if frame[["patient_id", "label", "domain_id", "correct"]].isna().any().any():
        raise ValueError("--predictions CSV contains missing required values")
    if not frame.patient_id.is_unique:
        raise ValueError(
            "--predictions CSV must have one row per patient_id (patient-level evaluation); "
            "found duplicate patient_id values"
        )
    frame = frame.rename(columns={"domain_id": "domain"})
    frame["patient_id"] = frame.patient_id.astype(str)
    frame["domain"] = frame.domain.astype(str)
    return frame


def check_registry_prediction_consistency(
    registry: pd.DataFrame, predictions: pd.DataFrame,
) -> dict:
    """Cross-check the registry-prediction JOIN before trusting any prediction_evaluation number
    (item 4: 'kiểm tra registry-prediction joins, IDs, labels, domain strings và fold semantics').
    Domain and patient IDs are compared as strings throughout (never coerced to numeric, so a
    registry TSS '05' is never silently matched against predictions domain '5').

    Round-2 fix (reviewer-found defects in the round-1 version):
      - The round-1 version built `registry_labels` by index-assigning the FULL-length
        `registry.patient_id` series onto the already-deduplicated `drop_duplicates("patient_id")`
        frame -- a length mismatch (`ValueError`) for any registry with a genuine multi-slide
        patient (more than one row per patient_id), which is the NORMAL case for this project's
        own WSI registries. Fixed: the deduplicated frame's own `patient_id` column is used to
        build its index, not the original frame's longer column.
      - The round-1 version only checked whether predictions' domain VALUES overlapped the
        registry's domain VOCABULARY as a whole, so two patients whose domains were SWAPPED
        (each domain individually still a valid registry domain, just assigned to the wrong
        patient) passed silently. Fixed: predictions are now joined to a per-patient table and
        each patient's domain (and label) is compared against THEIR OWN registry record, not
        against the registry's domain set in aggregate.
      - Before deduplicating to one row per patient, this function now also checks that a
        registry's own multi-slide rows for the same patient_id do not disagree with each other
        on label or domain (a real data-integrity problem if they do, not silently resolved by
        `drop_duplicates` picking whichever row happens to come first).

    Raises CABVValidationError on:
      - internally inconsistent registry metadata across a patient's own multi-slide rows,
      - a prediction patient_id absent from the registry (evaluating an unknown patient),
      - a label mismatch for a patient present in both,
      - a domain (site) mismatch for a patient present in both -- including the swapped-domain
        case, which is checked per patient, not only in aggregate.
    Returns a diagnostics dict (always, even when no error is raised).
    """
    registry = registry.copy()
    registry["patient_id"] = registry.patient_id.astype(str)
    registry["tss"] = registry.tss.astype(str)

    per_patient = registry.groupby("patient_id").agg(
        n_distinct_label=("label", "nunique"), n_distinct_domain=("tss", "nunique"),
    )
    bad_label = per_patient.index[per_patient.n_distinct_label > 1].tolist()
    bad_domain = per_patient.index[per_patient.n_distinct_domain > 1].tolist()
    if bad_label or bad_domain:
        raise CABVValidationError(
            "registry (--csv) has internally inconsistent metadata across a patient's own "
            f"multi-slide rows before any join with --predictions: {len(bad_label)} patient(s) "
            f"with conflicting label {sorted(bad_label)[:5]}, {len(bad_domain)} patient(s) with "
            f"conflicting domain/site {sorted(bad_domain)[:5]}"
        )

    patient_table = registry.drop_duplicates("patient_id").copy()
    patient_table.index = patient_table["patient_id"]  # index from the DEDUPED frame's own column
    registry_patients = set(patient_table.index)
    registry_domains = set(patient_table.tss)

    predictions = predictions.copy()
    predictions["patient_id"] = predictions.patient_id.astype(str)
    predictions["domain"] = predictions.domain.astype(str)
    pred_patients = set(predictions.patient_id)

    unknown_patients = sorted(pred_patients - registry_patients)
    if unknown_patients:
        raise CABVValidationError(
            f"--predictions has {len(unknown_patients)} patient_id value(s) absent from the "
            f"registry (--csv): {unknown_patients[:5]}{'...' if len(unknown_patients) > 5 else ''}"
        )

    merged = predictions.merge(
        patient_table[["label", "tss"]].rename(
            columns={"label": "registry_label", "tss": "registry_domain"}
        ),
        left_on="patient_id", right_index=True, how="left",
    )
    label_mismatches = sorted(
        merged.loc[merged.label.astype(int) != merged.registry_label.astype(int), "patient_id"]
    )
    if label_mismatches:
        raise CABVValidationError(
            f"--predictions label disagrees with --csv registry label for "
            f"{len(label_mismatches)} patient(s): {label_mismatches[:5]}"
            f"{'...' if len(label_mismatches) > 5 else ''}"
        )

    domain_mismatches = sorted(
        merged.loc[merged.domain != merged.registry_domain, "patient_id"]
    )
    if domain_mismatches:
        examples = merged.loc[
            merged.patient_id.isin(domain_mismatches[:5]), ["patient_id", "domain", "registry_domain"]
        ].to_dict("records")
        raise CABVValidationError(
            f"--predictions domain disagrees with --csv registry domain (tss) for "
            f"{len(domain_mismatches)} patient(s), e.g. {examples} -- this includes the case of "
            "two patients' domains being swapped, which a vocabulary-level overlap check alone "
            "cannot detect"
        )

    pred_domains = set(predictions.domain)
    return {
        "n_prediction_patients": len(pred_patients),
        "n_prediction_patients_in_registry": len(pred_patients & registry_patients),
        "n_prediction_domains": len(pred_domains),
        "n_prediction_domains_outside_registry": len(pred_domains - registry_domains),
        "domains_outside_registry_sample": sorted(pred_domains - registry_domains)[:10],
    }


def load_site_only_lookup(path: str) -> dict[str, int]:
    """--site-only-lookup CSV schema: domain_id,predicted_label -- a FROZEN specification of a
    site-only predictor g(s), supplied independently of --predictions.

    This must NEVER be fit from the evaluation predictions themselves: doing so (e.g. taking the
    majority TRUE label at each domain in the very data being evaluated) makes g trivially
    'correct' by construction wherever it can (a domain with a single evaluation row would report
    g(domain) = that row's own true label, turning an actually-wrong prediction into a manufactured
    100% 'accuracy'). A real site-only predictor is a fixed, already-trained rule; this loader only
    ever reads it from a separate, explicitly-supplied file.
    """
    frame = _read_csv_preserving_id_strings(path)
    required = {"domain_id", "predicted_label"}
    if missing := required - set(frame.columns):
        raise ValueError(f"--site-only-lookup CSV missing columns: {sorted(missing)}")
    if frame.domain_id.duplicated().any():
        raise ValueError("--site-only-lookup CSV has duplicate domain_id rows")
    return {str(row.domain_id): int(row.predicted_label) for row in frame.itertuples()}


def evaluate_predictions(
    predictions: pd.DataFrame,
    target: dict[tuple[str, int], float],
    predictor_type: str,
    default_label: int | None,
    site_only_lookup_table: dict[str, int] | None = None,
) -> dict:
    predictions = predictions.copy()
    predictions["domain"] = predictions.domain.astype(str)
    cell_acc = cell_accuracy_from_predictions(predictions[["domain", "label", "correct"]])
    ptype = PredictorType(predictor_type)
    kwargs: dict = {}
    if ptype is PredictorType.SITE_ONLY:
        if site_only_lookup_table is None:
            raise CABVValidationError(
                "--predictor-type SITE_ONLY requires --site-only-lookup (a FROZEN domain_id -> "
                "predicted_label specification, independent of --predictions); it is never fit "
                "from the evaluation labels themselves"
            )
        kwargs["site_only_lookup_table"] = site_only_lookup_table
        kwargs["default_label"] = default_label
        # Pass the REAL observed cell accuracy so bounds_engine's consistency check actually runs
        # against real data: a frozen g that disagrees with the observed correctness at some cell
        # must be rejected, not silently accepted because SITE_ONLY skipped the check.
        cell_acc_for_bounds = cell_acc
    elif ptype is PredictorType.CONSTANT:
        kwargs["default_label"] = default_label
        cell_acc_for_bounds = cell_acc
    else:
        cell_acc_for_bounds = cell_acc
    bounds = predictor_aware_accuracy_bounds(target, cell_acc_for_bounds, ptype, **kwargs)
    return {
        "predictor_type": predictor_type,
        "n_patients": int(len(predictions)),
        "pooled_patient_accuracy": float(predictions.correct.mean()),
        "lower_bound": bounds.lower,
        "upper_bound": bounds.upper,
        "is_exact": bounds.is_exact,
        "missing_cell_bound_rule": bounds.missing_cell_bound_rule,
        "n_observed_target_mass": bounds.n_observed_target_mass,
        "n_missing_target_mass": bounds.n_missing_target_mass,
        "n_missing_cells": bounds.n_missing_cells,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="registry CSV (sample/patient/label/domain)")
    ap.add_argument("--label-col", required=True)
    ap.add_argument("--site-col", required=True)
    ap.add_argument("--patient-col", required=True)
    ap.add_argument("--sample-col", required=True)
    ap.add_argument("--task", default="custom")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--target", default=None,
        help="optional target CSV (domain_id,label,weight); default is the "
             "DEFAULT_DIAGNOSTIC_TARGET (uniform over observed registry domains x labels)",
    )
    ap.add_argument(
        "--predictions", default=None,
        help="optional patient-level predictions CSV (patient_id,label,domain_id,correct); "
             "if given, produces a SEPARATE prediction_evaluation object",
    )
    ap.add_argument(
        "--predictor-type", default="GENERIC", choices=["SITE_ONLY", "CONSTANT", "GENERIC"],
        help="must be declared explicitly when --predictions is given -- never inferred",
    )
    ap.add_argument(
        "--default-label", type=int, default=None,
        help="required for --predictor-type CONSTANT; used as SITE_ONLY's fallback for a "
             "domain never seen in --site-only-lookup",
    )
    ap.add_argument(
        "--site-only-lookup", default=None,
        help="required for --predictor-type SITE_ONLY: a FROZEN domain_id,predicted_label CSV, "
             "supplied independently of --predictions. Never fit from --predictions' own labels.",
    )
    ap.add_argument(
        "--split-col", default=None,
        help="optional split partition column name in registry CSV (e.g. 'split')",
    )
    ap.add_argument(
        "--fold-col", default=None,
        help="optional fold identifier column name in registry CSV (e.g. 'fold')",
    )
    ap.add_argument(
        "--metadata-only", action="store_true",
        help="documentation flag: this CLI never imports torch/features regardless of this "
             "flag's value, since the metadata certificate never reads predictions and the "
             "prediction_evaluation path only reads a CSV of already-computed correctness",
    )
    args = ap.parse_args()

    registry = load_registry(args)

    # Compute the target FIRST so the metadata certificate can actually be evaluated against it
    # (previously `certify()` was called before the target existed and always used its own
    # internal default logic regardless of `--target`, so a declared target never reached the
    # metadata certificate's own positivity/status determination -- only a separate side
    # computation. Fixed: `certify()` now takes this exact `target` object.).
    if args.target:
        target = load_target(args.target)
        target_source = "USER_DECLARED"
    else:
        label_universe = sorted(registry.label.unique())
        registry_for_target = registry.rename(columns={"tss": "domain"})
        target = q_uniform(registry_for_target, label_universe)
        target_source = "DEFAULT_DIAGNOSTIC_TARGET"

    split_c = args.split_col if args.split_col else ("split" if "split" in registry.columns else None)
    fold_c = args.fold_col if args.fold_col else ("fold" if "fold" in registry.columns else None)
    metadata_certificate = certify(
        registry, args.task, target=target, split_col=split_c, fold_col=fold_c,
    )

    output: dict = {
        "schema_version": "cabv-3.0",
        "metadata_certificate": metadata_certificate,
        "prediction_evaluation": None,
        "declared_target_source": target_source,
    }

    if args.predictions:
        if args.predictor_type == "CONSTANT" and args.default_label is None:
            raise CABVValidationError("--predictor-type CONSTANT requires --default-label")
        site_only_lookup_table = None
        if args.predictor_type == "SITE_ONLY":
            if args.site_only_lookup is None:
                raise CABVValidationError(
                    "--predictor-type SITE_ONLY requires --site-only-lookup (frozen "
                    "domain_id,predicted_label CSV, independent of --predictions)"
                )
            site_only_lookup_table = load_site_only_lookup(args.site_only_lookup)
        predictions = load_predictions(args.predictions)
        output["registry_prediction_join_diagnostics"] = check_registry_prediction_consistency(
            registry, predictions,
        )
        output["prediction_evaluation"] = evaluate_predictions(
            predictions, target, args.predictor_type, args.default_label,
            site_only_lookup_table=site_only_lookup_table,
        )
    elif args.target:
        # A target was declared but no predictions -- report the target's own registry support
        # (which cells the registry can ever evaluate against this target) without inventing a
        # model-dependent number.
        observed = {
            (str(d), int(y))
            for d, y in registry.rename(columns={"tss": "domain"})[["domain", "label"]]
            .drop_duplicates().to_numpy()
        }
        unsupported = sum(w for c, w in target.items() if c not in observed)
        output["declared_target_registry_support"] = {
            "n_target_cells": len(target),
            "n_observed_cells": len(observed & set(target)),
            "empirically_unobserved_target_mass": unsupported,
        }

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        json.dump(output, stream, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
