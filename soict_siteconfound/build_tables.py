"""Emit LaTeX table bodies for the SOICT manuscript directly from artifacts.

Every number in the manuscript tables is produced here from the frozen JSON/CSV
files under ``results/``.  No value is typed by hand.  Fold-level dispersion is
reported as a sample standard deviation (ddof=1), matching the dispersion
already stored in ``site_probe_summary.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bounds_engine import (  # noqa: E402
    PredictorType,
    cell_accuracy_from_predictions,
    fixed_collection_accuracy_bounds,
    predictor_aware_accuracy_bounds,
    q_uniform,
)


def load(path: Path):
    with open(path) as stream:
        return json.load(stream)


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


def table_registry(results: Path) -> str:
    audit = load(results / "metadata_audit.json")
    certificates = load(results / "identifiability_certificates.json")
    folds = pd.read_csv(results / "tss_only_fivefold.csv")
    rows = []
    for task, pretty in (("lung", "Lung (LUAD/LUSC)"), ("kidney", "Kidney (KICH/KIRC/KIRP)")):
        meta, support = audit[task], certificates[task]["support"]
        group = folds[folds.task == task]
        seen = [f["test_seen_site_fraction"]
                for f in certificates[task]["fold_evaluability"]]
        rows.append(" & ".join([
            pretty,
            str(meta["n_slides"]), str(meta["n_patients"]),
            str(meta["n_tss"]),
            f'{meta["pure_tss"]}/{meta["n_tss"]}',
            str(meta["cross_class_tss"]),
            fmt(support["positivity_coverage"]),
            fmt(support["normalized_site_label_information"]),
            f'{fmt(group.accuracy.mean())} $\\pm$ {fmt(group.accuracy.std(ddof=1))}',
            f'{fmt(min(seen), 2)}--{fmt(max(seen), 2)}',
        ]) + r" \\")
    return "\n".join(rows)


def table_simulation_legacy_4500config(results: Path) -> str:
    """SUPERSEDED as the paper's primary simulation table (round 4): this is the original
    5x3x3x100=4,500-configuration protocol-mismatch sweep (reported/target/gap/coverage,
    no direct standardization estimator). Kept for the repository artifact and for the one
    coverage-collapse fact still cited in prose (Sect. 5); not \\rawinput by paper.tex any more
    -- see table_simulation_final for the table that is."""
    headline = load(results / "simulation" / "headline.json")
    rows = []
    for record in headline:
        rows.append(" & ".join([
            fmt(record["rho"], 2),
            fmt(record["reported_accuracy"]),
            fmt(record["target_accuracy"]),
            fmt(record["bias"]),
            fmt(record["target_ci_coverage"]),
            fmt(record["positivity_coverage"], 2),
        ]) + r" \\")
    return "\n".join(rows)


def table_simulation_final(results: Path) -> str:
    """E5.1 final, seed-first-corrected simulation (round 3/4 fix): the paper's primary
    Known-Truth table. Reads the CANONICAL artifact only (see
    results/revision_v3/simulation_v3/SUPERSEDED_ARTIFACTS.md) -- never the pre-correction
    monte_carlo_se_final.csv. Point-estimator error and midpoint-heuristic error are reported
    in one column, labelled by which applies (fraction_exact_support_complete is 0 or 1 at
    every rho in this grid, so the two never co-occur within one row here)."""
    se = pd.read_csv(results / "revision_v3" / "simulation_v3" / "monte_carlo_se_final_seed_first_CORRECTED.csv")
    runs = pd.read_csv(results / "revision_v3" / "simulation_v3" / "runs_final.csv")
    envelope_by_rho = runs.groupby("rho").envelope_width.mean()
    rows = []
    for _, r in se.iterrows():
        if r.fraction_exact_support_complete >= 0.5:
            est_label = (f'{fmt(r.point_error_mean_when_support_complete)} '
                         f'$\\pm$ {fmt(r.point_error_seed_first_se_when_support_complete)} (point)')
        else:
            est_label = (f'{fmt(r.midpoint_heuristic_error_mean_when_support_incomplete)} '
                         f'$\\pm$ {fmt(r.midpoint_heuristic_error_seed_first_se_when_support_incomplete)} (midpoint)')
        rows.append(" & ".join([
            fmt(r.rho, 2),
            f'{fmt(r.grid_mean_abs_error_pooled)} $\\pm$ {fmt(r.seed_first_se_abs_error_pooled)}',
            est_label,
            fmt(r.fraction_exact_support_complete, 2),
            fmt(envelope_by_rho.loc[r.rho], 3),
        ]) + r" \\")
    return "\n".join(rows)


def table_certificate_validation(results: Path) -> str:
    local = load(results / "identifiability_certificates.json")
    external = load(results / "pathorob_cabv_validation.json")["datasets"]
    danta = load(results / "danta_nsclc_cabv.json")
    quartets = list(external["tcga_2x2_quartets"]["subsets"].values())
    rows = []

    def line(name, unit, cert, n_units=None, status=None):
        supported = cert["full_site_label_target_support_complete"]
        # Under the uniform default target the identified-interval width of
        # the "Identified region" corollary (Corollary~\ref{cor:bound} in paper.tex) is
        # exactly the target mass on unobserved cells.
        omega = 1.0 - cert["positivity_coverage"]
        return " & ".join([
            name, unit,
            str(cert["n_observations"]) if n_units is None else n_units,
            str(cert["n_sites"]), str(cert["n_labels"]),
            fmt(cert["positivity_coverage"]), fmt(omega),
            str(cert["sites_with_identifiable_within_site_contrast"]),
            r"\textsc{complete}" if supported else r"\textsc{incomplete}",
        ]) + r" \\"

    rows.append(line("Local Lung registry", "slide", local["lung"]["support"]))
    rows.append(line("Local Kidney registry", "slide", local["kidney"]["support"]))
    rows.append(line("DANTA-MIL NSCLC (matched)", "patient", danta["support"]))
    rows.append(line("PathoROB Camelyon", "slide",
                     external["camelyon_balanced"]["certificate"]))
    rows.append(line("PathoROB Tolkach ESCA", "patch",
                     external["tolkach_esca_balanced"]["certificate"]))
    rows.append(line("PathoROB TCGA $4{\\times}4$", "slide",
                     external["tcga_4x4"]["certificate"]))
    coverage = np.mean([q["positivity_coverage"] for q in quartets])
    complete = all(q["full_site_label_target_support_complete"] for q in quartets)
    contrasts = int(np.mean(
        [q["sites_with_identifiable_within_site_contrast"] for q in quartets]
    ))
    rows.append(" & ".join([
        f"PathoROB TCGA $2{{\\times}}2$ ({len(quartets)} sets)", "slide",
        f"{len(quartets)}$\\times${quartets[0]['n_observations']}",
        str(quartets[0]["n_sites"]), str(quartets[0]["n_labels"]),
        fmt(coverage), fmt(1.0 - coverage), str(contrasts),
        r"\textsc{complete}" if complete else r"\textsc{violation}",
    ]) + r" \\")
    return "\n".join(rows)


def table_probe(results: Path) -> str:
    rows = []
    for threshold, directory in (("10 (headline)", results),
                                 ("5", results / "sensitivity_min5"),
                                 ("20", results / "sensitivity_min20")):
        summary = load(directory / "site_probe_summary.json")
        for cohort in ("TCGA-LUAD", "TCGA-LUSC"):
            item = summary[cohort]
            rows.append(" & ".join([
                cohort.replace("TCGA-", ""), threshold,
                str(item["n_sites"]), str(item["n_patients"]),
                fmt(item["chance_top1"]),
                f'{fmt(item["mean_balanced_accuracy"])} $\\pm$ '
                f'{fmt(item["fold_sd_balanced_accuracy"])}',
                f'{fmt(item["shuffled_mean_balanced_accuracy"])} $\\pm$ '
                f'{fmt(item["shuffled_sd_balanced_accuracy"])}',
                str(item["n_permutations"]),
                f'$\\leq${fmt(item["permutation_p_upper_bound"], 4)}',
            ]) + r" \\")
    return "\n".join(rows)


def table_oof(results: Path) -> str:
    report = load(results / "oof_clustered_inference.json")
    rows = []
    names = {"hier": "MIL-A", "ier": "MIL-B"}
    for method in ("hier", "ier"):
        item = report[method]
        gap = item["inference"]["correct"]
        seen, unseen = item["calibration"]["seen"], item["calibration"]["unseen"]
        rows.append(" & ".join([
            names[method],
            f'{fmt(gap["patient_bootstrap"]["estimate"])} '
            f'[{fmt(gap["patient_bootstrap"]["ci95"][0])}, '
            f'{fmt(gap["patient_bootstrap"]["ci95"][1])}]',
            fmt(gap["site_permutation"]["p_two_sided"], 5),
            f'{fmt(seen["adaptive_ece"])} / {fmt(unseen["adaptive_ece"])}',
            f'{fmt(seen["brier"])} / {fmt(unseen["brier"])}',
            f'{fmt(seen["nll"], 2)} / {fmt(unseen["nll"], 2)}',
        ]) + r" \\")
    return "\n".join(rows)


def table_consequence(results: Path) -> str:
    """Absolute accuracy plus the interval the registry actually identifies.

    R02/R05 fix: this used to read the R02-defective `partial_identification.json`, which
    applied the same generic [0,1] envelope to the TSS-only lookup as to the MIL models and
    reported a pooled-5-fold bound as if it were a single fixed predictor's sharp interval.
    Rebuilt on `bounds_engine` directly (the shared engine also used by the CLI and by
    revision_v3/w2_predictor_bounds_recompute.py) so this table can never again silently diverge
    from the corrected theory: TSS-only is an EXACT value (Corollary~\ref{prop:site-only} in
    paper.tex, "Exact value under X-invariance"), and MIL-A/MIL-B use the fixed-collection
    (per-fold-own-support) bound, not the narrower pooled fallback.
    """
    supp = load(results / "inference_supplement.json")
    hier_oof = pd.read_csv(results / "hier_patient_oof.csv").rename(columns={"tss": "domain"})
    hier_oof["domain"] = hier_oof.domain.astype(str)
    ier_oof = pd.read_csv(results / "ier_patient_oof.csv").rename(columns={"tss": "domain"})
    ier_oof["domain"] = ier_oof.domain.astype(str)
    registry = hier_oof[["patient_id", "domain", "label"]].drop_duplicates("patient_id")
    target = q_uniform(registry, label_universe=[0, 1])

    rows = []
    for name, key, oof in (("MIL-A", "MIL-A", hier_oof), ("MIL-B", "MIL-B", ier_oof)):
        acc = supp["models"][key]["accuracy"]
        fixed = fixed_collection_accuracy_bounds(oof, target, weight_scheme="patient_count")
        rows.append(" & ".join([
            name,
            fmt(acc["pooled_accuracy"]),
            fmt(acc["seen_accuracy"]),
            fmt(acc["unseen_accuracy"]),
            f'[{fmt(fixed.lower)}, {fmt(fixed.upper)}]',
            fmt(fixed.upper - fixed.lower),
        ]) + r" \\")

    mean_log_summary = load(results / "revision_v3/models/mean_logistic/summary.json")
    mean_log_oof = pd.read_csv(results / "revision_v3/models/mean_logistic/patient_oof.csv").rename(columns={"tss": "domain"})
    mean_log_oof["domain"] = mean_log_oof.domain.astype(str)
    mean_log_fixed = fixed_collection_accuracy_bounds(mean_log_oof, target, weight_scheme="patient_count")
    rows.append(" & ".join([
        "Mean-Logistic",
        fmt(mean_log_summary["pooled_patient_accuracy"]),
        fmt(mean_log_summary["seen_patient_accuracy"]),
        fmt(mean_log_summary["unseen_patient_accuracy"]),
        f'[{fmt(mean_log_fixed.lower)}, {fmt(mean_log_fixed.upper)}]',
        fmt(mean_log_fixed.upper - mean_log_fixed.lower),
    ]) + r" \\")

    g = registry.groupby("domain").label.agg(lambda x: int(x.value_counts().index[0])).to_dict()
    site_only = predictor_aware_accuracy_bounds(
        target, {}, PredictorType.SITE_ONLY, site_only_lookup_table=g,
    )
    # Patient-level pooled accuracy of the fold-wise train-majority TSS lookup (NOT
    # tss_only_fivefold.csv, which is computed at SLIDE level by audit_metadata.py's
    # load_task -- discovered this pass while reconciling this table against the manuscript's
    # existing "0.883" prose figure; using the slide-level number here would silently mix units
    # within one table row whose other two entries (MIL-A/MIL-B pooled accuracy) are patient-level).
    audit_metadata_path = Path(__file__).resolve().parent
    if str(audit_metadata_path) not in sys.path:
        sys.path.insert(0, str(audit_metadata_path))
    from audit_metadata import TASKS as _TASKS, load_task as _load_task  # noqa: E402
    frames = []
    for fold in range(5):
        frame = _load_task("Meta_Ours/w8yi_suite/common/splits", _TASKS["lung"], fold)
        patients = frame[["patient_id", "tss", "label", "split"]].drop_duplicates("patient_id")
        train = patients[patients.split == "train"]
        test = patients[patients.split == "test"]
        mapping = train.groupby("tss").label.agg(lambda x: int(x.value_counts().index[0]))
        default = int(train.label.value_counts().index[0])
        pred = test.tss.map(mapping).fillna(default).astype(int)
        frames.append(pd.DataFrame({"correct": (pred.to_numpy() == test.label.to_numpy())}))
    tss_pooled_accuracy = float(pd.concat(frames).correct.mean())
    rows.append(" & ".join([
        r"TSS-only lookup",
        fmt(tss_pooled_accuracy),
        "--", "--",
        f'{fmt(site_only.lower)} (exact, Cor.~\\ref{{prop:site-only}})',
        r"n/a (exact)",
    ]) + r" \\")
    return "\n".join(rows)


def table_inference(results: Path) -> str:
    """Seen-minus-unseen gaps: fold x label standardized estimand, domain-cluster bootstrap CI.

    R06/R07 fix (post-review, round 2): the pre-revision version of this table read
    `oof_clustered_inference.json`, which paired a patient-weighted point estimate/CI with a
    site-permutation p-value for a DIFFERENT statistic, and applied Holm correction with
    Holm_p=p in places. This version reads `results/revision_v3/inference_gap_recompute.csv`
    (accuracy, primary family) and `..._secondary.csv` (Brier/NLL/Confidence) -- both produced by
    `inference_engine.domain_cluster_bootstrap`, ONE estimand/resampling scheme throughout.

    No p-value or Holm-adjusted p-value is shown for ANY outcome: a null-simulation calibration
    check (`results/revision_v3/null_calibration.json`) found the accuracy bootstrap's empirical
    Type-I rate (0.066, n=4000 null datasets) measurably above the nominal 0.05 under a realistic
    domain-dependence structure -- not grossly miscalibrated, but not validated either -- so this
    table reports approximate CIs only, per instruction, rather than a significance claim. Brier/
    NLL/Confidence were not separately calibration-checked at all (continuous-outcome null
    simulation was out of this pass's time budget) and are CI-only for that additional reason.
    """
    primary = pd.read_csv(results / "revision_v3" / "inference_gap_recompute.csv")
    secondary = pd.read_csv(results / "revision_v3" / "inference_gap_recompute_secondary.csv")
    calib = load(results / "revision_v3" / "null_calibration.json")
    name_map = {"MIL-A (HIER)": "MIL-A", "MIL-B (IER)": "MIL-B"}
    digits_by_outcome = {"correct": 3, "brier": 3, "nll": 2, "confidence": 3}
    rows = []
    for model_key, name in name_map.items():
        acc_row = primary[primary.model == model_key].iloc[0]
        rows.append(" & ".join([
            name, "Accuracy",
            f'{fmt(acc_row.fold_label_standardized_gap, 3)} '
            f'[{fmt(acc_row.exploratory_percentile_bootstrap_ci95_low, 3)}, '
            f'{fmt(acc_row.exploratory_percentile_bootstrap_ci95_high, 3)}]',
            "checked: not met" if not calib["calibrated_within_3_se"] else "checked: met",
        ]) + r" \\")
        for outcome, pretty in (("brier", "Brier"), ("nll", "NLL"), ("confidence", "Confidence")):
            sec_row = secondary[
                (secondary.model == model_key) & (secondary.outcome == outcome)
            ].iloc[0]
            digits = digits_by_outcome[outcome]
            rows.append(" & ".join([
                "", pretty,
                f'{fmt(sec_row.fold_label_standardized_gap, digits)} '
                f'[{fmt(sec_row.exploratory_percentile_bootstrap_ci95_low, digits)}, '
                f'{fmt(sec_row.exploratory_percentile_bootstrap_ci95_high, digits)}]',
                "not checked",
            ]) + r" \\")
    return "\n".join(rows)


REVISION_V4_ROUND_DIR = "revision_v4_round4"


def table_e6_masking(results: Path) -> str:
    """External masked-evaluation on PathoROB-Camelyon (22,402 patches, 97 slides, 5 centers, 91 derived keys).

    Round-4 (H3) fix: this used to fall back silently across three candidate paths (round3 ->
    a hardcoded literal -> round2), so a missing round-4 artifact would render a table from a
    STALE round without any error. Now reads exactly one directory (REVISION_V4_ROUND_DIR,
    overridable via the SOICT_E6_RESULTS_DIR env var for reproduction-log/testing purposes) and
    raises FileNotFoundError -- never a silent fallback -- if that artifact is missing.
    """
    import os
    round_dir = os.environ.get("SOICT_E6_RESULTS_DIR", REVISION_V4_ROUND_DIR)
    csv_path = results / round_dir / "external_masking_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"required E6 artifact not found: {csv_path}. This build does not fall back to any "
            f"other round's directory; run revision_v4/e6_camelyon_protocol.py with "
            f"--output-dir {results / round_dir} first, or set SOICT_E6_RESULTS_DIR."
        )
    df = pd.read_csv(csv_path)

    # Pick representative rows: full support, seed 42 for 10%, 20%, 30%, 50%, and mixed subsampling
    rep_mask_ids = [
        "M_00pct_full_support",
        "M_10pct_seed42",
        "M_20pct_seed42",
        "M_30pct_seed42",
        "M_50pct_seed42",
        "M_mixed_2miss_subsample1slide"
    ]
    rep_df = df[df.mask_id.isin(rep_mask_ids)].copy()

    rows = []
    labels = {
        "M_00pct_full_support": "Full support ($M_Q=0$)",
        "M_10pct_seed42": "1 missing cell ($M_Q=0.10$)",
        "M_20pct_seed42": "2 missing cells ($M_Q=0.20$)",
        "M_30pct_seed42": "3 missing cells ($M_Q=0.30$)",
        "M_50pct_seed42": "5 missing cells ($M_Q=0.50$)",
        "M_mixed_2miss_subsample1slide": "Mixed: 2 missing + 1 slide/cell",
    }

    for _, row in rep_df.iterrows():
        name = labels.get(row.mask_id, row.mask_id)
        restr = f"{row.restricted_target_acc_primary:.3f}" if pd.notna(row.restricted_target_acc_primary) else "n/a"
        env = f"[{row.cabv_lower_primary:.3f}, {row.cabv_upper_primary:.3f}]"
        rows.append(" & ".join([
            name,
            f"{row.pooled_acc:.3f}",
            restr,
            env,
            f"{row.cabv_width_primary:.3f}",
            "Yes" if row.cabv_contains_primary else "No"
        ]) + r" \\")
    return "\n".join(rows)


BUILDERS = {
    "tab_registry": table_registry,
    "tab_simulation": table_simulation_final,
    "tab_certificate": table_certificate_validation,
    "tab_probe": table_probe,
    "tab_oof": table_oof,
    "tab_consequence": table_consequence,
    "tab_inference": table_inference,
    "tab_e6_masking": table_e6_masking,
}

# Written under a separate legacy/ subdirectory, never \rawinput by paper.tex, so a stale
# reference to it cannot silently reappear in the compiled PDF (round-3's original bug class).
LEGACY_BUILDERS = {
    "tab_simulation_legacy_4500config": table_simulation_legacy_4500config,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="soict_siteconfound/results")
    ap.add_argument("--out-dir", default="soict_siteconfound/manuscript/tables")
    args = ap.parse_args()
    results = Path(args.results)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, builder in BUILDERS.items():
        body = builder(results)
        (out / f"{name}.tex").write_text(
            f"% Generated by soict_siteconfound/build_tables.py -- do not edit.\n"
            f"{body}\n"
        )
        print(f"=== {name} ===\n{body}\n")
    legacy_out = out / "legacy"
    legacy_out.mkdir(parents=True, exist_ok=True)
    for name, builder in LEGACY_BUILDERS.items():
        body = builder(results)
        (legacy_out / f"{name}.tex").write_text(
            f"% Generated by soict_siteconfound/build_tables.py -- SUPERSEDED, artifact only,\n"
            f"% not \\rawinput by paper.tex. See results/revision_v3/simulation_v3/SUPERSEDED_ARTIFACTS.md.\n"
            f"{body}\n"
        )
        print(f"=== legacy/{name} (artifact only) ===\n{body}\n")


if __name__ == "__main__":
    main()
