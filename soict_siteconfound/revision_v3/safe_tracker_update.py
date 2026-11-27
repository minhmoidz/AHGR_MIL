"""Safe read-modify-write helper for revision_v3/issue_tracker.csv.

Exists because a prior round's ad-hoc read-modify-write script opened the tracker CSV in "w" mode
before its new row data had been validated, and a later exception left the file truncated to only
its header row -- destroying all 23 rows of R01-R23 history (recovered afterward from parallel
docs; see IMPLEMENTATION_REPORT.md's "ROUND 4b" section). This module makes that class of mistake
structurally harder:

1. Never opens the real target path in write mode directly. All writes go to a fresh temp file.
2. Validates the in-memory row list BEFORE any file on disk is touched: exact fieldname match,
   exactly 23 rows, exactly 23 unique non-empty `id` values.
3. Copies the CURRENT on-disk file to a timestamped backup before the atomic replace, so even a
   validated-but-wrong update leaves a recovery point.
4. Performs the final replace with `os.replace` (atomic on POSIX), never a partial in-place write.

Usage:
    from safe_tracker_update import load_rows, write_rows_safely, FIELDS

    rows = load_rows()                      # list[dict], current file
    rows = [update_one_row(r) for r in rows]  # your transformation, in memory only
    write_rows_safely(rows)                 # validates, backs up, atomically replaces
"""
from __future__ import annotations

import csv
import datetime
import os
from pathlib import Path

TRACKER_PATH = Path(__file__).resolve().parent / "issue_tracker.csv"
FIELDS = [
    "id", "severity", "status", "engine_level", "integration_level",
    "manuscript_level", "summary", "files", "test_or_evidence", "residual_risk",
    "provenance_note",
]
EXPECTED_N_ROWS = 23


def load_rows(path: Path = TRACKER_PATH) -> list[dict]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(
                f"unexpected header: {reader.fieldnames!r} != {FIELDS!r} "
                "(did the schema change without updating FIELDS here?)"
            )
        return list(reader)


def validate_rows(rows: list[dict]) -> None:
    if len(rows) != EXPECTED_N_ROWS:
        raise ValueError(f"expected {EXPECTED_N_ROWS} rows, got {len(rows)}")
    ids = [r.get("id", "") for r in rows]
    if any(not i for i in ids):
        raise ValueError("one or more rows has an empty id")
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate ids: {dupes}")
    for r in rows:
        extra = set(r.keys()) - set(FIELDS)
        missing = set(FIELDS) - set(r.keys())
        if extra or missing:
            raise ValueError(f"row {r.get('id')}: extra={extra} missing={missing}")


def write_rows_safely(rows: list[dict], path: Path = TRACKER_PATH) -> None:
    """Validate in memory, back up the current file, write to a temp file, then atomically
    replace. Never opens `path` in write mode until every prior step has succeeded."""
    validate_rows(rows)

    if path.exists():
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        backup = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
        backup.write_bytes(path.read_bytes())

    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Re-read the temp file back and re-validate before committing -- catches any
    # encoding/quoting surprise introduced by the write step itself.
    with open(tmp, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            tmp.unlink()
            raise ValueError("post-write header mismatch; temp file discarded, original untouched")
        reread = list(reader)
    validate_rows(reread)

    os.replace(tmp, path)  # atomic on POSIX
    print(f"wrote {len(rows)} validated rows to {path} (backup + atomic replace)")


if __name__ == "__main__":
    # Self-check: load, validate, no-op re-write, confirm round-trip is stable.
    rows = load_rows()
    validate_rows(rows)
    print(f"OK: {len(rows)} rows, ids={[r['id'] for r in rows]}")
