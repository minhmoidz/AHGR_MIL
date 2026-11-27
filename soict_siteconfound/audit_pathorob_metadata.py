"""Validate CABV against PathoROB's deliberately balanced support designs.

No PathoROB images or features are copied.  The output contains aggregate
support statistics plus source checksums for provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

try:
    from .identifiability_certificate import support_certificate
except ImportError:  # pragma: no cover
    from identifiability_certificate import support_certificate


FILES = {
    "camelyon_balanced": ("camelyon_reduced.csv", None),
    "tcga_4x4": ("tcga_4x4.csv", None),
    "tcga_2x2_quartets": ("tcga_2x2.csv", "subset"),
    "tolkach_esca_balanced": ("tolkach_esca_reduced.csv", None),
}


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def observational_registry(path: Path) -> tuple[pd.DataFrame, str]:
    frame = pd.read_csv(path)
    required = {"slide_id", "biological_class", "medical_center"}
    if missing := required - set(frame.columns):
        raise ValueError(f"{path}: missing {sorted(missing)}")
    columns = ["slide_id", "biological_class", "medical_center"]
    if "subset" in frame:
        columns.append("subset")
    slides = frame[columns].drop_duplicates()
    conflicts = slides.groupby("slide_id").agg(
        labels=("biological_class", "nunique"),
        sites=("medical_center", "nunique"),
    )
    if conflicts.sites.gt(1).any():
        raise ValueError(f"{path}: slide has conflicting centers")
    if conflicts.labels.gt(1).any():
        if "patch_id" not in frame:
            raise ValueError(f"{path}: multi-label slides lack patch IDs")
        columns.insert(1, "patch_id")
        slides = frame[columns].drop_duplicates()
        slides["sample_id"] = (
            slides.slide_id.astype(str) + "::" + slides.patch_id.astype(str)
        )
        unit = "patch"
    else:
        slides["sample_id"] = slides.slide_id.astype(str)
        unit = "slide"
    # R14 fix: PathoROB's released metadata carries no real patient identifier, only
    # slide_id (and patch_id for multi-label slides). support_certificate() requires a
    # "patient_id" column to run at all, so one is assigned here from slide_id purely as
    # the technical grouping key its arithmetic needs -- this is NOT a claim that slide_id
    # identifies a patient, and any patient-level number this could latently produce
    # (n_patients, patient-overlap, effective-support-by-patient-count) must never be
    # reported for this registry. compact() below deliberately excludes every such key;
    # the caller additionally records an explicit NOT_ASSESSED note per dataset.
    registry = slides.rename(columns={
        "biological_class": "label", "medical_center": "tss"
    }).assign(patient_id=lambda x: x.slide_id)
    return registry, unit


PATIENT_LEVEL_NOT_ASSESSED_NOTE = (
    "PATIENT_OVERLAP: NOT_ASSESSED. PathoROB's released metadata provides no real patient "
    "identifier for these designs -- only slide_id (and patch_id where multi-label). The "
    "underlying registry's 'patient_id' column is slide_id used purely as the technical unit "
    "key support_certificate() requires to run; it must not be read as a patient-identity or "
    "patient-leakage claim. See 'analysis_unit' for the actual, correctly-labelled unit."
)


def compact(certificate: dict) -> dict:
    keys = (
        "n_observations", "n_slides", "n_sites", "n_labels", "positivity_coverage",
        "sites_with_identifiable_within_site_contrast",
        "any_within_site_contrast_identifiable",
        "full_site_label_target_support_complete",
        "conditional_label_entropy_given_site_bits",
        "normalized_site_label_information", "site_only_bayes_accuracy",
    )
    # Defensive check (R14): the returned keys must never include a patient-keyed field for
    # this registry, since its "patient_id" is a slide_id placeholder, not a real identifier.
    forbidden = {"n_patients", "patient_overlap", "effective_support_by_min_patients_per_cell"}
    assert not (forbidden & set(keys)), "a patient-keyed field leaked into the PathoROB report"
    return {key: certificate[key] for key in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-root", required=True)
    ap.add_argument("--repo-root", help="optional PathoROB clone for git provenance")
    ap.add_argument("--out", default="soict_siteconfound/results/pathorob_cabv_validation.json")
    args = ap.parse_args()
    root = Path(args.metadata_root)
    report = {
        "source": "https://github.com/bifold-pathomics/PathoROB",
        "license_note": "See PathoROB and original dataset licenses before redistribution.",
        "commit": None,
        "datasets": {},
    }
    if args.repo_root:
        report["commit"] = subprocess.check_output(
            ["git", "-C", args.repo_root, "rev-parse", "HEAD"], text=True
        ).strip()
    for name, (filename, grouping) in FILES.items():
        path = root / filename
        slides, unit = observational_registry(path)
        entry = {"source_file": filename, "sha256": checksum(path),
                 "analysis_unit": unit,
                 "patient_level_checks": PATIENT_LEVEL_NOT_ASSESSED_NOTE}
        if grouping is None:
            entry["certificate"] = compact(support_certificate(slides))
        else:
            entry["subsets"] = {
                str(group): compact(support_certificate(part))
                for group, part in slides.groupby(grouping)
            }
            values = list(entry["subsets"].values())
            entry["summary"] = {
                "n_subsets": len(values),
                "all_have_local_contrast_support": all(
                    value["any_within_site_contrast_identifiable"] for value in values
                ),
                "all_have_full_site_label_support": all(
                    value["full_site_label_target_support_complete"] for value in values
                ),
                "min_positivity_coverage": min(
                    value["positivity_coverage"] for value in values
                ),
            }
        report["datasets"][name] = entry
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
