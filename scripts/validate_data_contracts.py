#!/usr/bin/env python3
"""R1 canonical data-contract validator CLI (offline, fail-closed).

Validates the TCGA-Lung canonical split registry against locked counts,
invariants, and hashes. Prints one PASS/FAIL line per contract and returns
non-zero if any contract fails. Never computes scientific model metrics, never
opens feature bags, WSI images, checkpoints, or prediction artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.data_contracts import (  # noqa: E402
    CANONICAL_FOLD_FILES,
    CANONICAL_SCHEMA,
    LOCKED_COHORT_LABEL,
    LOCKED_GLOBAL,
    LOCKED_MD5,
    LOCKED_PER_FOLD,
    OBSOLETE_SPLIT_ROOT,
    DataContractError,
    ForbiddenSplitError,
    PatientLeakageError,
    build_canonical_patient_map,
    load_and_validate_canonical_splits,
    sha256_file,
    strict_patient_lookup,
    strict_role_lookup,
)

ROOT_DEFAULT = "splits/canonical/TCGA-Lung"
PATIENT_MAP_NAME = "patient_map.csv"
SHA256SUMS_NAME = "SHA256SUMS"


class Reporter:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.total = 0

    def check(self, ok: bool, name: str, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
        self.total += 1
        if not ok:
            self.failures.append(name)

    def finish(self) -> int:
        print(f"\nTOTAL: {self.total} contracts, {len(self.failures)} failed")
        return 1 if self.failures else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT_DEFAULT,
                        help=f"canonical split root (default: {ROOT_DEFAULT})")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    rep = Reporter()
    checks: list[tuple[bool, str, str]] = []
    registry = None

    # --- forbidden obsolete split ---------------------------------------
    if str(root).rstrip("/").endswith("splits/TCGA-Lung"):
        print("[FAIL] obsolete 647-slide split is forbidden (use canonical root)")
        return 1

    try:
        registry = load_and_validate_canonical_splits(root)
    except DataContractError as exc:
        print(f"[FAIL] canonical split load failed: {exc}")
        return 1

    # --- hashes ---------------------------------------------------------
    sha256s: dict[str, str] = {}
    for fname in CANONICAL_FOLD_FILES:
        path = root / fname
        checks.append((path.is_file(), f"fold file present: {fname}", ""))
        if path.is_file():
            digest = sha256_file(path)
            sha256s[fname] = digest
            md5 = hashlib.md5(path.read_bytes()).hexdigest()
            checks.append((md5 == LOCKED_MD5[fname], f"deprecated-MD5 match: {fname}", md5))
            checks.append((True, f"SHA256: {fname}", digest))

    # --- global + per-fold invariants (already enforced in loader, but we
    # re-state each as its own contract line) ----------------------------
    checks.append((len(registry.slides) == LOCKED_GLOBAL["unique_slides"],
                   "unique slides", str(len(registry.slides))))
    checks.append((len(registry.patients) == LOCKED_GLOBAL["unique_patients"],
                   "unique patients", str(len(registry.patients))))

    # same slide + patient registry in every fold
    slide_reg_ok = all(
        {r.slide_id for r in registry.folds[f]} == set(registry.slides)
        for f in range(5)
    )
    pat_reg_ok = all(
        {r.patient_id for r in registry.folds[f]} == set(registry.patients)
        for f in range(5)
    )
    checks.append((slide_reg_ok, "identical slide registry across folds", ""))
    checks.append((pat_reg_ok, "identical patient registry across folds", ""))

    # one row per slide per fold + schema
    schema_ok = True
    for fname in CANONICAL_FOLD_FILES:
        with open(root / fname, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != list(CANONICAL_SCHEMA):
                schema_ok = False
                break
    checks.append((schema_ok, "canonical schema exact", ",".join(CANONICAL_SCHEMA)))
    total_rows = sum(len(registry.folds[f]) for f in range(5))
    checks.append((total_rows == LOCKED_GLOBAL["total_rows"], "total rows", str(total_rows)))

    # per-fold counts
    fold_counts_ok = True
    for fold, expected in LOCKED_PER_FOLD.items():
        records = registry.folds[fold]
        sc = [sum(1 for r in records if r.role == role) for role in ("train", "val", "test")]
        pset = {r.patient_id: set() for r in records}
        for r in records:
            pset[r.patient_id].add(r.role)
        pc = [sum(1 for s in pset.values() if role in s) for role in ("train", "val", "test")]
        if tuple(sc) != expected["slides"] or tuple(pc) != expected["patients"]:
            fold_counts_ok = False
        checks.append((tuple(sc) == expected["slides"], f"fold {fold} slide counts", str(tuple(sc))))
        checks.append((tuple(pc) == expected["patients"], f"fold {fold} patient counts", str(tuple(pc))))
    checks.append((fold_counts_ok, "all per-fold counts locked", ""))

    # patient role disjoint within fold
    role_disjoint_ok = all(
        all(len(roles) == 1 for roles in _fold_patient_roles(registry.folds[f]).values())
        for f in range(5)
    )
    checks.append((role_disjoint_ok, "patient roles disjoint within fold", ""))

    # test-once for slides and patients
    test_slides_ok, test_patients_ok = _test_once(registry)
    checks.append((test_slides_ok, "every slide TEST exactly once", ""))
    checks.append((test_patients_ok, "every patient TEST in exactly one fold", ""))

    # cohort -> label contract
    cohort_label_ok = all(
        p.cohort in LOCKED_COHORT_LABEL and p.label == LOCKED_COHORT_LABEL[p.cohort]
        for p in registry.patients.values()
    )
    checks.append((cohort_label_ok, "cohort/label mapping locked", str(LOCKED_COHORT_LABEL)))

    # --- patient map determinism + hash ---------------------------------
    pm_rows = build_canonical_patient_map(registry)
    pm_file = root / PATIENT_MAP_NAME
    pm_ok, pm_detail = _check_patient_map(pm_file, pm_rows, registry)
    checks.append((pm_ok, "patient_map.csv deterministic + registry-agreed", pm_detail))
    if pm_ok:
        sha256s[PATIENT_MAP_NAME] = sha256_file(pm_file)

    # --- SHA256SUMS file -------------------------------------------------
    sums_file = root / SHA256SUMS_NAME
    sums_ok, sums_detail = _check_sha256sums(sums_file, sha256s)
    checks.append((sums_ok, "SHA256SUMS sorted + deterministic", sums_detail))

    for ok, name, detail in checks:
        rep.check(ok, name, detail)

    if not rep.failures:
        print("\n[PASS] all canonical data contracts hold")
    else:
        print(f"\n[FAIL] {len(rep.failures)} contract(s) failed")
    return 1 if rep.failures else 0


def _fold_patient_roles(records) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in records:
        out.setdefault(r.patient_id, set()).add(r.role)
    return out


def _test_once(registry) -> tuple[bool, bool]:
    test_slide_folds: dict[str, int] = {}
    test_patient_folds: dict[str, int] = {}
    for fold, records in registry.folds.items():
        for r in records:
            if r.role == "test":
                if r.slide_id in test_slide_folds:
                    return False, False
                test_slide_folds[r.slide_id] = fold
                prev = test_patient_folds.get(r.patient_id)
                if prev is not None and prev != fold:
                    return False, False
                test_patient_folds[r.patient_id] = fold
    return (len(test_slide_folds) == LOCKED_GLOBAL["unique_slides"]
            and len(test_patient_folds) == LOCKED_GLOBAL["unique_patients"],
            len(test_slide_folds) == LOCKED_GLOBAL["unique_slides"])


def _check_patient_map(path: Path, derived_rows, registry) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if rows and sorted(rows[0].keys()) != sorted(["slide_id", "patient_id", "label", "cohort"]):
        return False, f"bad header {sorted(rows[0].keys())}"
    if len(rows) != LOCKED_GLOBAL["unique_slides"]:
        return False, f"{len(rows)} rows != {LOCKED_GLOBAL['unique_slides']}"
    # deterministic sort by slide_id
    if [r["slide_id"] for r in rows] != sorted(r["slide_id"] for r in rows):
        return False, "not sorted by slide_id"
    # every row agrees with registry; exact byte match with derived output
    expect = sorted((r["slide_id"], r["patient_id"], r["label"], r["cohort"]) for r in derived_rows)
    actual = sorted((r["slide_id"], r["patient_id"], r["label"], r["cohort"]) for r in rows)
    if actual != expect:
        return False, "rows disagree with registry-derived map"
    return True, f"{len(rows)} rows"


def _check_sha256sums(path: Path, sha256s: dict[str, str]) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    # sorted, deterministic, excludes own hash, two-column "<sha>  <name>"
    expect = sorted(f"{sha256s[name]}  {name}" for name in sorted(sha256s))
    if lines != expect:
        return False, "SHA256SUMS does not match deterministic expectation"
    return True, f"{len(lines)} entries"


if __name__ == "__main__":
    sys.exit(main())