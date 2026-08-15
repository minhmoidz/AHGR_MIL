"""R1 data-contract primitives for the TCGA-Lung canonical split.

Pure-Python, offline, fail-closed. This module intentionally imports NO model
code, NO Torch, NO CUDA, NO training/evaluation/sensitivity code and opens NO
feature bags, WSI images, checkpoints, logits, or prediction artifacts.

All lookups are total and unique. Missing values raise explicit exceptions.
There is deliberately no ``.get(key, default)`` style fallback, no
``drop_duplicates`` hiding, and no ``mean(label)`` coercion anywhere.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Mapping

# --------------------------------------------------------------------------
# Locked canonical facts (from the R0 audited registry, not guessed)
# --------------------------------------------------------------------------

CANONICAL_SPLIT_ROOT = "splits/canonical/TCGA-Lung"
OBSOLETE_SPLIT_ROOT = "splits/TCGA-Lung"  # 647-slide legacy split, FORBIDDEN
CANONICAL_FOLD_FILES = ("fold_0.csv", "fold_1.csv", "fold_2.csv", "fold_3.csv", "fold_4.csv")
CANONICAL_SCHEMA = ("slide_id", "patient_id", "split", "label", "cohort")
CANONICAL_ROLES = frozenset({"train", "val", "test"})
CANONICAL_LABELS = frozenset({"0", "1"})
CANONICAL_COHORTS = frozenset({"TCGA-LUAD", "TCGA-LUSC"})

LOCKED_GLOBAL = {
    "unique_slides": 1043,
    "unique_patients": 946,
    "folds": 5,
    "rows_per_fold": 1043,
    "total_rows": 5215,
}

# cohort -> label mapping observed from the locked registry; encode as contract.
LOCKED_COHORT_LABEL = {
    "TCGA-LUAD": "0",
    "TCGA-LUSC": "1",
}

# per-fold (train, val, test) slide counts and (train, val, test) patient counts
LOCKED_PER_FOLD = {
    0: {"slides": (571, 257, 215), "patients": (568, 188, 190)},
    1: {"slides": (571, 270, 202), "patients": (568, 188, 190)},
    2: {"slides": (576, 256, 211), "patients": (568, 188, 190)},
    3: {"slides": (577, 261, 205), "patients": (570, 188, 188)},
    4: {"slides": (577, 256, 210), "patients": (570, 188, 188)},
}

# MD5 values from the audited CHECKSUMS.md5 (verified pre-R1, kept for the
# deprecated-MD5 check only; SHA256 is the new provenance standard).
LOCKED_MD5 = {
    "fold_0.csv": "fe49ced81a33a6277314a7aa0ebd3a3a",
    "fold_1.csv": "6aed76a1c393c684aea377a580a8d91c",
    "fold_2.csv": "f502b4240609084874ba0483bd19d26e",
    "fold_3.csv": "94489a3e6e46d9a765e65b1644cf7924",
    "fold_4.csv": "d45a67d3421844bfee9c79797db73313",
}

# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------


class DataContractError(Exception):
    """Base class for all R1 data-contract failures."""


class SchemaError(DataContractError):
    """CSV schema / header mismatch."""


class DuplicateSlideError(DataContractError):
    """A slide appears more than once for a single (fold, row) contract."""


class MissingMappingError(DataContractError):
    """A required mapping key is absent; no fallback is allowed."""


class ConflictingMappingError(DataContractError):
    """The same key maps to inconsistent values."""


class PatientLeakageError(DataContractError):
    """A patient leaks across disjoint roles/folds."""


class FoldCoverageError(DataContractError):
    """Slide/patient coverage across folds violates the registry contract."""


class ForbiddenSplitError(DataContractError):
    """A forbidden split (obsolete 647-slide, or inner split misuse) was used."""


class FeatureManifestError(DataContractError):
    """A feature manifest violates the bound-artifact contract."""


class InnerSplitManifestError(DataContractError):
    """A future inner-split manifest violates its contract."""


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SlideRecord:
    """One canonical (fold, slide) row."""

    fold: int
    slide_id: str
    patient_id: str
    role: str
    label: str
    cohort: str


@dataclass(frozen=True)
class PatientRecord:
    """One canonical patient with global-consistent label/cohort."""

    patient_id: str
    label: str
    cohort: str


@dataclass
class CanonicalSplits:
    """Validated canonical split registry (read-only)."""

    folds: dict[int, list[SlideRecord]] = field(default_factory=dict)
    slides: dict[str, dict[int, SlideRecord]] = field(default_factory=dict)
    patients: dict[str, PatientRecord] = field(default_factory=dict)
    patient_folds: dict[str, dict[int, str]] = field(default_factory=dict)

    def slide(self, fold: int, slide_id: str) -> SlideRecord:
        try:
            return self.slides[slide_id][fold]
        except KeyError:
            raise MissingMappingError(
                f"slide {slide_id!r} has no record in fold {fold}"
            ) from None

    def patient_role(self, fold: int, patient_id: str) -> str:
        try:
            return self.patient_folds[patient_id][fold]
        except KeyError:
            raise MissingMappingError(
                f"patient {patient_id!r} has no role in fold {fold}"
            ) from None

    def patient(self, patient_id: str) -> PatientRecord:
        try:
            return self.patients[patient_id]
        except KeyError:
            raise MissingMappingError(f"patient {patient_id!r} unknown") from None


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Canonical split loading + validation
# --------------------------------------------------------------------------


def _iter_csv_rows(path) -> Iterator[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != list(CANONICAL_SCHEMA):
            raise SchemaError(
                f"{path}: header {reader.fieldnames} != canonical {list(CANONICAL_SCHEMA)}"
            )
        for row in reader:
            yield row


def _check_role(value: str, where: str) -> str:
    if value not in CANONICAL_ROLES:
        raise SchemaError(f"{where}: unknown role {value!r}; allowed {sorted(CANONICAL_ROLES)}")
    return value


def _check_label(value: str, where: str) -> str:
    if value not in CANONICAL_LABELS:
        raise SchemaError(f"{where}: unknown label {value!r}; allowed {sorted(CANONICAL_LABELS)}")
    return value


def _check_cohort(value: str, where: str) -> str:
    if value not in CANONICAL_COHORTS:
        raise SchemaError(f"{where}: unknown cohort {value!r}; allowed {sorted(CANONICAL_COHORTS)}")
    return value


def load_and_validate_canonical_splits(
    split_root: str | os.PathLike,
    expected_md5: Mapping[str, str] | None = None,
) -> CanonicalSplits:
    """Load and fully validate the five canonical fold CSVs.

    Raises DataContractError subclasses on ANY violation. No warnings.
    """
    root = Path(split_root)
    if not root.is_dir():
        raise SchemaError(f"canonical split root not found: {root}")
    if str(root).rstrip("/").endswith("splits/TCGA-Lung") or OBSOLETE_SPLIT_ROOT in str(root):
        raise ForbiddenSplitError(
            f"{root} is the obsolete 647-slide split; use {CANONICAL_SPLIT_ROOT}"
        )

    expected_md5 = LOCKED_MD5 if expected_md5 is None else expected_md5
    folds: dict[int, list[SlideRecord]] = {}
    slides: dict[str, dict[int, SlideRecord]] = {}
    patients: dict[str, PatientRecord] = {}
    patient_folds: dict[str, dict[int, str]] = {}

    for fold, fname in enumerate(CANONICAL_FOLD_FILES):
        path = root / fname
        if not path.is_file():
            raise SchemaError(f"missing canonical fold file: {path}")
        if expected_md5.get(fname):
            actual_md5 = hashlib.md5(path.read_bytes()).hexdigest()
            if actual_md5 != expected_md5[fname]:
                raise SchemaError(
                    f"{fname}: MD5 {actual_md5} != locked {expected_md5[fname]} "
                    "(deprecated check; bytes must be unchanged)"
                )
        records: list[SlideRecord] = []
        seen_slides: set[str] = set()
        fold_patient_roles: dict[str, str] = {}
        for row in _iter_csv_rows(path):
            slide_id = row["slide_id"].strip()
            patient_id = row["patient_id"].strip()
            role = _check_role(row["split"].strip(), f"{fname}:{slide_id}")
            label = _check_label(row["label"].strip(), f"{fname}:{slide_id}")
            cohort = _check_cohort(row["cohort"].strip(), f"{fname}:{slide_id}")
            for v, name in ((slide_id, "slide_id"), (patient_id, "patient_id")):
                if not v:
                    raise SchemaError(f"{fname}: blank {name}")

            if slide_id in seen_slides:
                raise DuplicateSlideError(f"{fname}: duplicate slide {slide_id!r}")
            seen_slides.add(slide_id)

            # role must be consistent for all slides of a patient within a fold
            prev_role = fold_patient_roles.get(patient_id)
            if prev_role is not None and prev_role != role:
                raise ConflictingMappingError(
                    f"{fname}: patient {patient_id!r} has roles {prev_role} and {role} "
                    "within the same fold"
                )
            fold_patient_roles[patient_id] = role

            rec = SlideRecord(fold=fold, slide_id=slide_id, patient_id=patient_id,
                              role=role, label=label, cohort=cohort)
            records.append(rec)
            slides.setdefault(slide_id, {})[fold] = rec
            patient_folds.setdefault(patient_id, {})[fold] = role

            # global label/cohort consistency for the patient
            existing = patients.get(patient_id)
            if existing is None:
                patients[patient_id] = PatientRecord(patient_id, label, cohort)
            elif (existing.label, existing.cohort) != (label, cohort):
                raise ConflictingMappingError(
                    f"patient {patient_id!r}: conflicting (label, cohort) "
                    f"{existing.label}/{existing.cohort} vs {label}/{cohort}"
                )

        if len(records) != LOCKED_GLOBAL["rows_per_fold"]:
            raise SchemaError(
                f"{fname}: {len(records)} rows != locked {LOCKED_GLOBAL['rows_per_fold']}"
            )
        folds[fold] = records

    result = CanonicalSplits(folds=folds, slides=slides, patients=patients,
                             patient_folds=patient_folds)
    _validate_global_invariants(result)
    _validate_per_fold_counts(result)
    return result


def _validate_global_invariants(reg: CanonicalSplits) -> None:
    if len(reg.slides) != LOCKED_GLOBAL["unique_slides"]:
        raise FoldCoverageError(
            f"unique slides {len(reg.slides)} != locked {LOCKED_GLOBAL['unique_slides']}"
        )
    if len(reg.patients) != LOCKED_GLOBAL["unique_patients"]:
        raise FoldCoverageError(
            f"unique patients {len(reg.patients)} != locked {LOCKED_GLOBAL['unique_patients']}"
        )

    # same slide registry in every fold; same patient registry in every fold
    for fold in range(LOCKED_GLOBAL["folds"]):
        fold_slides = set(reg.folds[fold][i].slide_id for i in range(len(reg.folds[fold])))
        fold_patients = set(reg.folds[fold][i].patient_id for i in range(len(reg.folds[fold])))
        if fold_slides != set(reg.slides):
            raise FoldCoverageError(f"fold {fold}: slide registry differs from global")
        if fold_patients != set(reg.patients):
            raise FoldCoverageError(f"fold {fold}: patient registry differs from global")

    # every slide appears in TEST exactly once across the five folds
    test_slide_folds: dict[str, int] = {}
    for fold, records in reg.folds.items():
        for rec in records:
            if rec.role == "test":
                if rec.slide_id in test_slide_folds:
                    raise PatientLeakageError(
                        f"slide {rec.slide_id!r} is TEST in folds {test_slide_folds[rec.slide_id]} and {fold}"
                    )
                test_slide_folds[rec.slide_id] = fold
    if len(test_slide_folds) != LOCKED_GLOBAL["unique_slides"]:
        raise FoldCoverageError(
            f"TEST slides across folds {len(test_slide_folds)} != {LOCKED_GLOBAL['unique_slides']}"
        )

    # every patient appears in TEST in exactly ONE fold (patients may hold
    # multiple TEST slides inside that single fold)
    test_patient_folds: dict[str, int] = {}
    for fold, records in reg.folds.items():
        for rec in records:
            if rec.role == "test":
                prev = test_patient_folds.get(rec.patient_id)
                if prev is not None and prev != fold:
                    raise PatientLeakageError(
                        f"patient {rec.patient_id!r} is TEST in folds {prev} and {fold}"
                    )
                test_patient_folds[rec.patient_id] = fold
    if len(test_patient_folds) != LOCKED_GLOBAL["unique_patients"]:
        raise FoldCoverageError(
            f"TEST patients across folds {len(test_patient_folds)} != {LOCKED_GLOBAL['unique_patients']}"
        )

    # patient role disjointness within each fold is enforced during load;
    # cohort -> label contract
    for cohort, label in LOCKED_COHORT_LABEL.items():
        for pat in reg.patients.values():
            if pat.cohort == cohort and pat.label != label:
                raise ConflictingMappingError(
                    f"cohort {cohort} patient {pat.patient_id!r} has label {pat.label} != {label}"
                )


def _validate_per_fold_counts(reg: CanonicalSplits) -> None:
    for fold, expected in LOCKED_PER_FOLD.items():
        records = reg.folds[fold]
        slide_counts = [0, 0, 0]
        patient_role_sets: dict[str, set[str]] = {}
        for rec in records:
            idx = {"train": 0, "val": 1, "test": 2}[rec.role]
            slide_counts[idx] += 1
            patient_role_sets.setdefault(rec.patient_id, set()).add(rec.role)
        patient_counts = [
            sum(1 for s in patient_role_sets.values() if "train" in s),
            sum(1 for s in patient_role_sets.values() if "val" in s),
            sum(1 for s in patient_role_sets.values() if "test" in s),
        ]
        if tuple(slide_counts) != expected["slides"]:
            raise FoldCoverageError(
                f"fold {fold}: slide counts {tuple(slide_counts)} != {expected['slides']}"
            )
        if tuple(patient_counts) != expected["patients"]:
            raise FoldCoverageError(
                f"fold {fold}: patient counts {tuple(patient_counts)} != {expected['patients']}"
            )


# --------------------------------------------------------------------------
# Canonical patient map
# --------------------------------------------------------------------------


def build_canonical_patient_map(validated: CanonicalSplits) -> list[dict[str, str]]:
    """Return the deterministic global slide->patient/label/cohort rows.

    One row per unique slide (1043). Derived only after every fold agreed on
    the mapping (guaranteed by load_and_validate_canonical_splits). Sorted by
    slide_id. No split/role column (role varies by fold).
    """
    rows: list[dict[str, str]] = []
    for slide_id, fold_map in validated.slides.items():
        # any fold record carries the global-consistent patient/label/cohort
        rec = next(iter(fold_map.values()))
        rows.append({"slide_id": slide_id, "patient_id": rec.patient_id,
                     "label": rec.label, "cohort": rec.cohort})
    rows.sort(key=lambda r: r["slide_id"])
    return rows


# --------------------------------------------------------------------------
# Strict lookups
# --------------------------------------------------------------------------


def strict_patient_lookup(validated: CanonicalSplits, slide_id: str) -> PatientRecord:
    """Total lookup: slide -> patient/label/cohort. Raises on missing."""
    if slide_id not in validated.slides:
        raise MissingMappingError(f"slide {slide_id!r} not in canonical registry")
    rec = next(iter(validated.slides[slide_id].values()))
    return PatientRecord(rec.patient_id, rec.label, rec.cohort)


def strict_role_lookup(validated: CanonicalSplits, outer_fold: int, patient_id: str) -> str:
    """Total lookup: (outer_fold, patient_id) -> role. Raises on missing."""
    if outer_fold not in validated.patient_folds.get(patient_id, {}):
        raise MissingMappingError(
            f"patient {patient_id!r} has no role in outer fold {outer_fold}"
        )
    return validated.patient_folds[patient_id][outer_fold]


# --------------------------------------------------------------------------
# Future inner-split manifest validation
# --------------------------------------------------------------------------

INNER_ROLES = frozenset({"TRAIN", "VALIDATION"})
INNER_SOURCE_ROLE = "train"


def validate_inner_split_manifest(path, validated: CanonicalSplits) -> dict:
    """Validate a future inner-split manifest (canonical TRAIN population only).

    Returns the manifest rows plus per-fold/per-class counts.
    """
    path = Path(path)
    if not path.is_file():
        raise InnerSplitManifestError(f"inner split manifest not found: {path}")
    rows = []
    seen: set[tuple[int, str]] = set()
    required = {"outer_fold", "patient_id", "label", "cohort", "inner_role",
                "n_slides", "source_outer_role"}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if set(reader.fieldnames or []) != set(required):
            raise InnerSplitManifestError(
                f"{path}: header {reader.fieldnames} != required {sorted(required)}"
            )
        for row in reader:
            rows.append(row)
    per_fold_union: dict[int, set[str]] = {}
    for row in rows:
        fold = int(row["outer_fold"])
        pid = row["patient_id"]
        key = (fold, pid)
        if key in seen:
            raise InnerSplitManifestError(f"duplicate (outer_fold, patient_id): {key}")
        seen.add(key)
        if row["source_outer_role"] != INNER_SOURCE_ROLE:
            raise InnerSplitManifestError(
                f"{key}: source_outer_role {row['source_outer_role']!r} != 'train'"
            )
        if row["inner_role"] not in INNER_ROLES:
            raise InnerSplitManifestError(f"{key}: inner_role {row['inner_role']!r} invalid")
        actual_role = strict_role_lookup(validated, fold, pid)
        if actual_role != "train":
            raise PatientLeakageError(
                f"{key}: patient {pid!r} has canonical role {actual_role!r} in fold {fold}, "
                "must be train for inner-split population"
            )
        label = strict_patient_lookup(validated, _any_slide_of(validated, pid)).label
        if label != row["label"]:
            raise ConflictingMappingError(f"{key}: label {row['label']!r} != canonical {label}")
        per_fold_union.setdefault(fold, set()).add(pid)

    # union of inner TRAIN+VALIDATION patients must equal canonical TRAIN patients per fold
    for fold in range(LOCKED_GLOBAL["folds"]):
        canon_train = {pid for pid, roles in validated.patient_folds.items()
                       if roles.get(fold) == "train"}
        if per_fold_union.get(fold, set()) != canon_train:
            missing = canon_train - per_fold_union.get(fold, set())
            extra = per_fold_union.get(fold, set()) - canon_train
            raise FoldCoverageError(
                f"fold {fold}: inner union != canonical TRAIN; missing {len(missing)}, extra {len(extra)}"
            )
    return _inner_counts(rows)


def _any_slide_of(validated: CanonicalSplits, patient_id: str) -> str:
    for slide_id, fold_map in validated.slides.items():
        if next(iter(fold_map.values())).patient_id == patient_id:
            return slide_id
    raise MissingMappingError(f"patient {patient_id!r} has no slides")


def _inner_counts(rows: list[dict]) -> dict:
    counts: dict[str, dict] = {}
    for fold in range(LOCKED_GLOBAL["folds"]):
        sub = [r for r in rows if int(r["outer_fold"]) == fold]
        per_class: dict[str, dict[str, int]] = {}
        for r in sub:
            per_class.setdefault(r["label"], {}).setdefault(r["inner_role"], 0)
            per_class[r["label"]][r["inner_role"]] += 1
        train_patients = len({r["patient_id"] for r in sub if r["inner_role"] == "TRAIN"})
        val_patients = len({r["patient_id"] for r in sub if r["inner_role"] == "VALIDATION"})
        counts[fold] = {
            "inner_train_patients": train_patients,
            "inner_validation_patients": val_patients,
            "inner_train_slides": sum(int(r["n_slides"]) for r in sub if r["inner_role"] == "TRAIN"),
            "inner_validation_slides": sum(int(r["n_slides"]) for r in sub if r["inner_role"] == "VALIDATION"),
            "per_class": per_class,
        }
    return counts


# --------------------------------------------------------------------------
# Feature-manifest validation (synthetic/test metadata only — never opens bags)
# --------------------------------------------------------------------------

FEATURE_MANIFEST_REQUIRED = {
    "slide_id", "patient_id", "artifact_relative_path", "artifact_sha256",
    "artifact_size_bytes", "n_patches", "feature_dim", "feature_dtype",
    "coord_dtype", "extractor_id", "extractor_version_or_commit",
}
LOCKED_FEATURE_DIM = 1536
LOCKED_FEATURE_DTYPE = "float32"
LOCKED_COORD_DTYPE = "int64"


def validate_feature_manifest(path, validated: CanonicalSplits) -> list[dict]:
    """Validate a feature-manifest against the schema + canonical registry.

    Uses only manifest metadata (paths/sizes/hashes) — NEVER opens a bag.
    """
    path = Path(path)
    if not path.is_file():
        raise FeatureManifestError(f"feature manifest not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("artifacts"), list):
        raise FeatureManifestError("feature manifest must be JSON object with 'artifacts' list")

    rows: list[dict] = []
    seen_slides: set[str] = set()
    for i, art in enumerate(data["artifacts"]):
        missing = FEATURE_MANIFEST_REQUIRED - set(art)
        if missing:
            raise FeatureManifestError(f"artifact[{i}]: missing fields {sorted(missing)}")
        slide_id = art["slide_id"]
        if slide_id in seen_slides:
            raise FeatureManifestError(f"artifact[{i}]: duplicate slide {slide_id!r}")
        seen_slides.add(slide_id)
        # slide must be in canonical registry
        if slide_id not in validated.slides:
            raise FeatureManifestError(f"artifact[{i}]: slide {slide_id!r} not in canonical registry")
        # slide -> patient must match registry
        rec = strict_patient_lookup(validated, slide_id)
        if art["patient_id"] != rec.patient_id:
            raise FeatureManifestError(
                f"artifact[{i}]: slide {slide_id!r} patient {art['patient_id']!r} != registry {rec.patient_id}"
            )
        rel = art["artifact_relative_path"]
        if os.path.isabs(rel) or rel.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", rel):
            raise FeatureManifestError(f"artifact[{i}]: absolute path not allowed: {rel!r}")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", art["artifact_sha256"]):
            raise FeatureManifestError(f"artifact[{i}]: invalid sha256 {art['artifact_sha256']!r}")
        if not isinstance(art["artifact_size_bytes"], int) or art["artifact_size_bytes"] < 0:
            raise FeatureManifestError(f"artifact[{i}]: invalid size")
        if not isinstance(art["n_patches"], int) or art["n_patches"] < 0:
            raise FeatureManifestError(f"artifact[{i}]: invalid n_patches")
        if art["feature_dim"] != LOCKED_FEATURE_DIM:
            raise FeatureManifestError(
                f"artifact[{i}]: feature_dim {art['feature_dim']} != {LOCKED_FEATURE_DIM}"
            )
        if art["feature_dtype"] != LOCKED_FEATURE_DTYPE:
            raise FeatureManifestError(
                f"artifact[{i}]: feature_dtype {art['feature_dtype']} != {LOCKED_FEATURE_DTYPE}"
            )
        if art["coord_dtype"] != LOCKED_COORD_DTYPE:
            raise FeatureManifestError(
                f"artifact[{i}]: coord_dtype {art['coord_dtype']} != {LOCKED_COORD_DTYPE}"
            )
        rows.append(art)

    # registry slides missing from the manifest (if manifest is declared full)
    if data.get("declares_full_registry") is True:
        registered = set(validated.slides)
        extra = seen_slides - registered
        missing = registered - seen_slides
        if extra:
            raise FeatureManifestError(f"extra slides not in registry: {sorted(extra)[:5]} ...")
        if missing:
            raise FeatureManifestError(f"registry slides missing from manifest: {sorted(missing)[:5]} ...")
    return rows