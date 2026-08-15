"""R1 data-contract tests (hermetic + read-only canonical registry).

Failure-path tests use synthetic fixtures under tmp_path. Real-contract tests
read the committed canonical split registry read-only. No feature bags, WSI
images, checkpoints, predictions, or model code are accessed; no Torch.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from contracts.data_contracts import (  # noqa: E402
    CANONICAL_FOLD_FILES,
    CANONICAL_SCHEMA,
    LOCKED_GLOBAL,
    LOCKED_PER_FOLD,
    OBSOLETE_SPLIT_ROOT,
    ConflictingMappingError,
    DataContractError,
    DuplicateSlideError,
    FeatureManifestError,
    FoldCoverageError,
    ForbiddenSplitError,
    InnerSplitManifestError,
    MissingMappingError,
    PatientLeakageError,
    SchemaError,
    build_canonical_patient_map,
    load_and_validate_canonical_splits,
    sha256_file,
    strict_patient_lookup,
    strict_role_lookup,
    validate_feature_manifest,
    validate_inner_split_manifest,
)

CANONICAL_ROOT = REPO_ROOT / "splits" / "canonical" / "TCGA-Lung"
INNER_DEV = REPO_ROOT / "splits" / "development" / "TCGA-Lung" / "inner_train_v1.csv"
INNER_META = REPO_ROOT / "splits" / "development" / "TCGA-Lung" / "inner_train_v1.metadata.json"
MANIFEST = REPO_ROOT / "provenance" / "r1_data_contract_manifest.json"
FEATURE_SCHEMA = REPO_ROOT / "provenance" / "feature_manifest.schema.json"
FEATURE_STATUS = REPO_ROOT / "provenance" / "feature_binding_status.json"


def load_registry():
    return load_and_validate_canonical_splits(CANONICAL_ROOT)


# --------------------------------------------------------------------------
# Canonical schema + counts
# --------------------------------------------------------------------------


def test_canonical_schema_exact():
    for fname in CANONICAL_FOLD_FILES:
        with open(CANONICAL_ROOT / fname, newline="", encoding="utf-8") as fh:
            assert csv.DictReader(fh).fieldnames == list(CANONICAL_SCHEMA)


def test_canonical_global_counts():
    reg = load_registry()
    assert len(reg.slides) == LOCKED_GLOBAL["unique_slides"] == 1043
    assert len(reg.patients) == LOCKED_GLOBAL["unique_patients"] == 946
    total = sum(len(reg.folds[f]) for f in range(5))
    assert total == LOCKED_GLOBAL["total_rows"] == 5215
    assert all(len(reg.folds[f]) == 1043 for f in range(5))


def test_canonical_per_fold_counts():
    reg = load_registry()
    for fold, expected in LOCKED_PER_FOLD.items():
        records = reg.folds[fold]
        sc = [sum(1 for r in records if r.role == role) for role in ("train", "val", "test")]
        pset = {r.patient_id: set() for r in records}
        for r in records:
            pset[r.patient_id].add(r.role)
        pc = [sum(1 for s in pset.values() if role in s) for role in ("train", "val", "test")]
        assert tuple(sc) == expected["slides"]
        assert tuple(pc) == expected["patients"]


# --------------------------------------------------------------------------
# Registry invariants
# --------------------------------------------------------------------------


def test_same_slide_and_patient_registry_in_every_fold():
    reg = load_registry()
    for f in range(5):
        assert {r.slide_id for r in reg.folds[f]} == set(reg.slides)
        assert {r.patient_id for r in reg.folds[f]} == set(reg.patients)


def test_one_row_per_slide_per_fold():
    reg = load_registry()
    for f in range(5):
        slide_ids = [r.slide_id for r in reg.folds[f]]
        assert len(slide_ids) == len(set(slide_ids))


def test_slide_mapping_total_and_unique():
    reg = load_registry()
    # total: every slide resolves
    for slide_id in reg.slides:
        pat = strict_patient_lookup(reg, slide_id)
        assert pat.patient_id
    # unique: each slide -> one patient
    mapping = {sid: strict_patient_lookup(reg, sid).patient_id for sid in reg.slides}
    assert len(mapping) == 1043


def test_patient_label_and_cohort_consistency():
    reg = load_registry()
    for pid, pat in reg.patients.items():
        assert pat.label in ("0", "1")
        assert pat.cohort in ("TCGA-LUAD", "TCGA-LUSC")


def test_patient_roles_disjoint_within_fold():
    reg = load_registry()
    for f in range(5):
        roles = {}
        for r in reg.folds[f]:
            roles.setdefault(r.patient_id, set()).add(r.role)
        assert all(len(s) == 1 for s in roles.values())


def test_each_slide_is_test_exactly_once():
    reg = load_registry()
    seen = {}
    for f, records in reg.folds.items():
        for r in records:
            if r.role == "test":
                assert r.slide_id not in seen, f"slide {r.slide_id} TEST twice"
                seen[r.slide_id] = f
    assert len(seen) == 1043


def test_each_patient_is_test_exactly_once():
    reg = load_registry()
    seen = {}
    for f, records in reg.folds.items():
        for r in records:
            if r.role == "test":
                prev = seen.get(r.patient_id)
                assert prev is None or prev == f, f"patient {r.patient_id} TEST in {prev} and {f}"
                seen[r.patient_id] = f
    assert len(seen) == 946


def test_cohort_label_mapping_locked():
    reg = load_registry()
    for pat in reg.patients.values():
        if pat.cohort == "TCGA-LUAD":
            assert pat.label == "0"
        elif pat.cohort == "TCGA-LUSC":
            assert pat.label == "1"


def test_fold_sha256_matches_manifest():
    data = json.loads(MANIFEST.read_text())
    for fname in CANONICAL_FOLD_FILES:
        assert data["sha256"][fname] == sha256_file(CANONICAL_ROOT / fname)


def test_patient_map_byte_deterministic():
    reg = load_registry()
    rows = build_canonical_patient_map(reg)
    assert len(rows) == 1043
    assert [r["slide_id"] for r in rows] == sorted(r["slide_id"] for r in rows)
    # regenerate twice -> byte identical
    rows2 = build_canonical_patient_map(reg)
    assert rows == rows2
    # committed file matches
    with open(CANONICAL_ROOT / "patient_map.csv", newline="", encoding="utf-8") as fh:
        committed = list(csv.DictReader(fh))
    assert [(r["slide_id"], r["patient_id"], r["label"], r["cohort"]) for r in committed] == \
        [(r["slide_id"], r["patient_id"], r["label"], r["cohort"]) for r in rows]


def test_obsolete_647_split_is_rejected(tmp_path):
    fake = tmp_path / "splits" / "TCGA-Lung"
    fake.mkdir(parents=True)
    (fake / "fold_0.csv").write_text("")
    with pytest.raises(ForbiddenSplitError):
        load_and_validate_canonical_splits(fake)


# --------------------------------------------------------------------------
# Hermetic failure paths
# --------------------------------------------------------------------------


def _write_fold(root: Path, name: str, rows: list[tuple], header=None) -> Path:
    header = header or list(CANONICAL_SCHEMA)
    path = root / name
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _pad(rows: list[tuple], n: int = 1043) -> list[tuple]:
    """Pad fixture rows with unique filler slides/patients to the locked fold size."""
    filled = list(rows)
    taken = {r[0] for r in rows}
    i = 0
    while len(filled) < n:
        sid = f"FILL-{i}"
        if sid not in taken:
            filled.append((sid, f"FP-{i}", "train", "0", "TCGA-LUAD"))
            taken.add(sid)
        i += 1
    return filled


def _base_fixture(tmp_path) -> tuple[Path, list]:
    """Returns (root, rows) for one minimal valid fold (2 slides)."""
    root = tmp_path / "splits" / "canonical" / "TCGA-Lung"
    root.mkdir(parents=True)
    rows = [
        ("S1", "P1", "train", "0", "TCGA-LUAD"),
        ("S2", "P1", "train", "0", "TCGA-LUAD"),
    ]
    return root, rows


def test_duplicate_slide_fails(tmp_path):
    root, rows = _base_fixture(tmp_path)
    rows = [("S1", "P1", "train", "0", "TCGA-LUAD"),
            ("S1", "P1", "train", "0", "TCGA-LUAD")]
    _write_fold(root, "fold_0.csv", _pad(rows))
    with pytest.raises(DuplicateSlideError):
        load_and_validate_canonical_splits(root, expected_md5={})


def test_missing_slide_fails(tmp_path):
    reg = load_registry()
    with pytest.raises(MissingMappingError):
        strict_patient_lookup(reg, "TCGA-NOT-A-SLIDE")


def test_conflicting_patient_mapping_fails(tmp_path):
    root, _ = _base_fixture(tmp_path)
    rows = [("S1", "P1", "train", "0", "TCGA-LUAD"),
            ("S2", "P2", "train", "0", "TCGA-LUAD"),
            ("S3", "P1", "val", "0", "TCGA-LUAD")]
    _write_fold(root, "fold_0.csv", _pad(rows))
    _write_fold(root, "fold_1.csv", _pad(rows))
    with pytest.raises(ConflictingMappingError):
        load_and_validate_canonical_splits(root, expected_md5={})


def test_conflicting_patient_label_fails(tmp_path):
    root, _ = _base_fixture(tmp_path)
    rows = [("S1", "P1", "train", "0", "TCGA-LUAD")]
    _write_fold(root, "fold_0.csv", _pad(rows))
    _write_fold(root, "fold_1.csv", _pad([("S1", "P1", "train", "1", "TCGA-LUAD")]))
    with pytest.raises(ConflictingMappingError):
        load_and_validate_canonical_splits(root, expected_md5={})


def test_unknown_role_fails(tmp_path):
    root, rows = _base_fixture(tmp_path)
    rows = [("S1", "P1", "validation", "0", "TCGA-LUAD"),
            ("S2", "P2", "TRAIN", "0", "TCGA-LUAD")]
    _write_fold(root, "fold_0.csv", _pad(rows))
    with pytest.raises(SchemaError):
        load_and_validate_canonical_splits(root, expected_md5={})


def test_missing_role_lookup_fails():
    reg = load_registry()
    with pytest.raises(MissingMappingError):
        strict_role_lookup(reg, 0, "TCGA-NOT-A-PATIENT")


def test_no_train_role_fallback_pattern():
    """No `.get(key, <role-string>)` fallback anywhere in contract/gate code."""
    src = Path(__file__).resolve().parents[1] / "contracts" / "data_contracts.py"
    text = src.read_text()
    import ast
    tree = ast.parse(text)
    doc = ast.get_docstring(tree) or ""
    code = text.replace(doc, "", 1)  # drop module docstring
    import re
    for line in code.splitlines():
        if ".get(" in line and re.search(r'\.get\([^)]*,\s*["\'](?:train|val|test|TRAIN|VAL|TEST)["\']', line):
            raise AssertionError(f"role fallback in data_contracts: {line.strip()}")
    assert "drop_duplicates" not in code, "data_contracts must not call drop_duplicates"
    assert "mean(" not in code, "data_contracts must not call mean("
    # role fallback in the sensitivity gate is gone too
    gate = REPO_ROOT / "diagnostics" / "sensitivity_diagnostic_gate" / "scripts" / "run_sensitivity_gate.py"
    if gate.is_file():
        gtree = ast.parse(gate.read_text())
        for node in ast.walk(gtree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "get" and node.args and len(node.args) >= 2:
                    dflt = node.args[1]
                    if isinstance(dflt, ast.Constant) and isinstance(dflt.value, str) and dflt.value.upper() in ("TRAIN", "VALIDATION", "VAL", "TEST"):
                        raise AssertionError(f"role .get fallback in gate: line {node.lineno}")
        # the two strict lookups exist
        gtext = gate.read_text()
        assert gtext.count("_strict_inner_role(role,") >= 2


# --------------------------------------------------------------------------
# Inner split
# --------------------------------------------------------------------------


def test_inner_split_uses_outer_train_only():
    reg = load_registry()
    rows = list(csv.DictReader(open(INNER_DEV)))
    for r in rows:
        assert r["source_outer_role"] == "train"
        assert strict_role_lookup(reg, int(r["outer_fold"]), r["patient_id"]) == "train"


def test_inner_split_excludes_outer_val_and_test():
    reg = load_registry()
    for r in csv.DictReader(open(INNER_DEV)):
        role = strict_role_lookup(reg, int(r["outer_fold"]), r["patient_id"])
        assert role == "train"


def test_inner_split_is_patient_disjoint():
    rows = list(csv.DictReader(open(INNER_DEV)))
    for fold in range(5):
        tr = {r["patient_id"] for r in rows if int(r["outer_fold"]) == fold and r["inner_role"] == "TRAIN"}
        va = {r["patient_id"] for r in rows if int(r["outer_fold"]) == fold and r["inner_role"] == "VALIDATION"}
        assert tr.isdisjoint(va)


def test_inner_split_union_equals_outer_train():
    reg = load_registry()
    rows = list(csv.DictReader(open(INNER_DEV)))
    for fold in range(5):
        union = {r["patient_id"] for r in rows if int(r["outer_fold"]) == fold}
        canon_train = {pid for pid, roles in reg.patient_folds.items() if roles.get(fold) == "train"}
        assert union == canon_train


def test_inner_split_is_deterministic():
    reg = load_registry()
    rows1 = list(csv.DictReader(open(INNER_DEV)))
    import subprocess
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_inner_train_manifest.py")],
        capture_output=True, text=True, check=False,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    rows2 = list(csv.DictReader(open(INNER_DEV)))
    assert rows1 == rows2


def test_inner_split_requires_retraining():
    meta = json.loads(INNER_META.read_text())
    assert meta["requires_retraining"] is True
    assert meta["compatible_with_existing_checkpoints"] is False
    assert meta["scientific_use_status"] == "NOT_ACTIVE_UNTIL_R5_AND_RETRAINING"


def test_global_union_overlap_is_not_used_as_fold_leakage_check():
    reg = load_registry()
    # The correct check is per fold: each fold's inner population must be
    # disjoint from that fold's outer TEST patients.
    rows = list(csv.DictReader(open(INNER_DEV)))
    for fold in range(5):
        inner = {r["patient_id"] for r in rows if int(r["outer_fold"]) == fold}
        outer_test = {r.patient_id for r in reg.folds[fold] if r.role == "test"}
        assert inner.isdisjoint(outer_test)
    # The false global-union guard is NOT a leakage measure: a patient is TEST
    # in exactly one fold and may be TRAIN or VAL in the other folds, so global
    # train/test overlap across folds is expected and non-zero.
    union_train = {pid for pid, roles in reg.patient_folds.items()
                   if any(role == "train" for role in roles.values())}
    union_test = {pid for pid, roles in reg.patient_folds.items()
                  if any(role == "test" for role in roles.values())}
    overlap = union_train & union_test
    assert len(overlap) > 0, "expected non-zero cross-fold train/test overlap by design"
    assert len(overlap) < len(reg.patients), "not every patient is train+test across folds"
    # the old spec's "946" figure was a union-size artifact, not a leakage count


# --------------------------------------------------------------------------
# Feature manifest
# --------------------------------------------------------------------------


def _valid_artifact(slide_id="S1", patient_id="P1", **kw):
    base = {
        "slide_id": slide_id,
        "patient_id": patient_id,
        "artifact_relative_path": f"features/{slide_id}.pt",
        "artifact_sha256": "a" * 64,
        "artifact_size_bytes": 1024,
        "n_patches": 100,
        "feature_dim": 1536,
        "feature_dtype": "float32",
        "coord_dtype": "int64",
        "extractor_id": "uni_v2",
        "extractor_version_or_commit": "abcdef1234567890",
    }
    base.update(kw)
    return base


def _write_feature_manifest(tmp_path, artifacts, declares_full=False):
    path = tmp_path / "features_manifest.json"
    data = {"artifacts": artifacts}
    if declares_full:
        data["declares_full_registry"] = True
    path.write_text(json.dumps(data))
    return path


def test_feature_manifest_rejects_unbound_training():
    status = json.loads(FEATURE_STATUS.read_text())
    assert status["status"] == "UNBOUND_R1_NO_FEATURE_ACCESS"
    assert status["real_feature_bags_inspected"] is False
    assert status["blocks_training"] is True


def test_feature_manifest_rejects_absolute_paths(tmp_path):
    reg = load_registry()
    slide = next(iter(reg.slides))
    art = _valid_artifact(slide, strict_patient_lookup(reg, slide).patient_id,
                          artifact_relative_path="/abs/data/x.pt")
    with pytest.raises(FeatureManifestError):
        validate_feature_manifest(_write_feature_manifest(tmp_path, [art]), reg)


def test_feature_manifest_rejects_wrong_dtype_or_dimension(tmp_path):
    reg = load_registry()
    slide = next(iter(reg.slides))
    pid = strict_patient_lookup(reg, slide).patient_id
    for bad, value in (("feature_dim", 1024), ("feature_dtype", "float64"),
                       ("coord_dtype", "int32")):
        art = _valid_artifact(slide, pid, **{bad: value})
        with pytest.raises(FeatureManifestError):
            validate_feature_manifest(_write_feature_manifest(tmp_path, [art]), reg)


def test_feature_manifest_rejects_duplicate_missing_or_extra_slides(tmp_path):
    reg = load_registry()
    slide = next(iter(reg.slides))
    pid = strict_patient_lookup(reg, slide).patient_id
    # duplicate
    dup = [_valid_artifact(slide, pid), _valid_artifact(slide, pid)]
    with pytest.raises(FeatureManifestError):
        validate_feature_manifest(_write_feature_manifest(tmp_path, dup), reg)
    # missing registry slide (declares full)
    with pytest.raises(FeatureManifestError):
        validate_feature_manifest(
            _write_feature_manifest(tmp_path, [_valid_artifact(slide, pid)], declares_full=True), reg)
    # extra slide not in registry
    extra = _valid_artifact("NOT-A-SLIDE", "P-XYZ")
    with pytest.raises(FeatureManifestError):
        validate_feature_manifest(_write_feature_manifest(tmp_path, [extra]), reg)
    # slide -> patient mismatch
    mismatch = _valid_artifact(slide, "TCGA-WRONG-PATIENT")
    with pytest.raises(FeatureManifestError):
        validate_feature_manifest(_write_feature_manifest(tmp_path, [mismatch]), reg)


def test_feature_manifest_rejects_invalid_sha256(tmp_path):
    reg = load_registry()
    slide = next(iter(reg.slides))
    pid = strict_patient_lookup(reg, slide).patient_id
    art = _valid_artifact(slide, pid, artifact_sha256="xyz")
    with pytest.raises(FeatureManifestError):
        validate_feature_manifest(_write_feature_manifest(tmp_path, [art]), reg)


def test_feature_manifest_rejects_nan_counts(tmp_path):
    reg = load_registry()
    slide = next(iter(reg.slides))
    pid = strict_patient_lookup(reg, slide).patient_id
    for bad in ("n_patches", "artifact_size_bytes"):
        art = _valid_artifact(slide, pid, **{bad: "NaN"})
        with pytest.raises(FeatureManifestError):
            validate_feature_manifest(_write_feature_manifest(tmp_path, [art]), reg)


# --------------------------------------------------------------------------
# No model / torch import
# --------------------------------------------------------------------------


def test_data_contract_code_does_not_import_model_or_torch():
    src = (REPO_ROOT / "contracts" / "data_contracts.py").read_text()
    for token in ("import torch", "from torch", "import torchvision", "from models",
                  "import core_ours", "from core_ours", "import sklearn", "cuda"):
        assert token not in src, f"data_contracts must not import/use {token!r}"
    cli = (REPO_ROOT / "scripts" / "validate_data_contracts.py").read_text()
    for token in ("import torch", "from models", "sklearn", "cuda"):
        assert token not in cli, f"CLI must not import/use {token!r}"
    builder = (REPO_ROOT / "scripts" / "build_inner_train_manifest.py").read_text()
    for token in ("import torch", "sklearn", "cuda"):
        assert token not in builder, f"builder must not import/use {token!r}"


# --------------------------------------------------------------------------
# Manifest schema self-consistency
# --------------------------------------------------------------------------


def test_r1_manifest_records_locked_counts():
    data = json.loads(MANIFEST.read_text())
    assert data["r0_base_commit"] == "eb778254ce6189297e6d394ef6a4cd2e60f77a3c"
    assert data["locked_global_counts"]["unique_slides"] == 1043
    assert data["locked_global_counts"]["unique_patients"] == 946
    assert data["feature_binding"]["status"] == "UNBOUND_R1_NO_FEATURE_ACCESS"


def test_feature_schema_json_valid():
    schema = json.loads(FEATURE_SCHEMA.read_text())
    assert schema["properties"]["artifacts"]["items"]["required"] == [
        "slide_id", "patient_id", "artifact_relative_path", "artifact_sha256",
        "artifact_size_bytes", "n_patches", "feature_dim", "feature_dtype",
        "coord_dtype", "extractor_id", "extractor_version_or_commit",
    ]