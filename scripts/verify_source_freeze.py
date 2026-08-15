#!/usr/bin/env python3
"""R0 source-freeze verifier (offline, fail-closed).

Verifies that the current checkout satisfies the source-freeze manifest at
provenance/source_freeze_manifest.json. It NEVER accesses datasets, feature
bags, checkpoints, predictions, or TEST artifacts; it never imports
training/evaluation code; and it makes NO network calls. Remote reachability
is intentionally left to the separate clean-clone verification.

Exit code is non-zero on any mismatch so CI / humans can fail closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


# Paths that must never be read/hashed/listed by this verifier.
EXCLUDED_PREFIXES = (
    "data/",
    "data_cache/",
    "results/",
    "checkpoints/",
    "splits/",
    "features/",
    "TEST",
    "test_bags",
    "predictions",
    "cache/",
    "tmp/",
    "logs/",
    "diagnostics/",
)


def run_git(cwd: Path, *args: str) -> str:
    """Run a read-only git command and return stdout stripped. Never touches network."""
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)!r} failed in {cwd}: {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_git_worktree(path: Path) -> bool:
    return (path / ".git").exists()


def repo_is_clean(path: Path) -> bool:
    out = run_git(path, "status", "--porcelain")
    return out == ""


def gitlink_of_parent(parent_root: Path, subpath: str) -> str:
    """Return the gitlink SHA recorded by the parent tree at HEAD for subpath."""
    entries = run_git(parent_root, "ls-tree", "HEAD", subpath)
    parts = entries.split()
    if not parts or parts[0] != "160000":
        raise RuntimeError(f"{subpath!r} is not a gitlink in parent HEAD")
    return parts[2]


def commit_exists_locally(repo: Path, sha: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def verify_manifest(root: Path, manifest: dict) -> list:
    """Return list of (ok: bool, message: str) checks. Fail-closed."""
    results = []
    errors = []

    schema_version = manifest.get("schema_version")
    if schema_version is None:
        errors.append("manifest missing schema_version")
    results.append((schema_version is not None, f"schema_version present: {schema_version!r}"))

    parent_sec = manifest.get("parent") or {}
    repos = manifest.get("repositories") or []

    # 1. Every required repository/gitlink is declared.
    declared_paths = {r.get("path") for r in repos}
    required_paths = {r.get("path") for r in repos if r.get("required", True)}
    results.append(
        (bool(required_paths), f"required repositories declared: {sorted(required_paths)}")
    )
    for missing in sorted(required_paths - declared_paths):
        errors.append(f"required repository {missing!r} missing from manifest")
    results.append(
        (not (required_paths - declared_paths), "all required repositories declared in manifest")
    )

    # 2. Every declared repository has a URL in the manifest (no invention).
    for r in repos:
        url = r.get("url")
        if not url:
            errors.append(f"repository {r.get('path')!r} missing url in manifest")
    results.append(
        (all(r.get("url") for r in repos), "every repository has a remote URL in manifest")
    )

    # 3. Source/config/test files in the manifest match their SHA256 values.
    source_files = manifest.get("source_files") or {}
    hash_ok = True
    for rel, expected in sorted(source_files.items()):
        if any(rel.startswith(p) for p in EXCLUDED_PREFIXES):
            errors.append(f"forbidden path listed in source_files: {rel}")
            hash_ok = False
            continue
        fp = root / rel
        if not fp.is_file():
            errors.append(f"source file missing: {rel}")
            hash_ok = False
            continue
        actual = sha256_of(fp)
        if actual != expected:
            errors.append(f"SHA256 mismatch for {rel}: expected {expected}, got {actual}")
            hash_ok = False
    results.append((hash_ok, "source/config/test files match manifest SHA256 values"))

    # 4. Parent worktree must be clean.
    try:
        parent_clean = repo_is_clean(root)
    except RuntimeError as exc:
        errors.append(f"parent repo not readable: {exc}")
        parent_clean = False
    results.append((parent_clean, "parent worktree is clean"))
    if not parent_clean:
        errors.append("parent worktree is dirty (no canonical run allowed)")

    # 5. Nested repositories: initialized, HEAD == gitlink, clean, commits exist.
    for r in repos:
        subpath = r.get("path")
        sub_root = root / subpath
        name = subpath
        if not is_git_worktree(sub_root):
            errors.append(f"nested repo not initialized: {name}")
            results.append((False, f"{name}: directory initialized"))
            continue
        results.append((True, f"{name}: directory initialized"))
        try:
            gitlink = gitlink_of_parent(root, subpath)
        except RuntimeError as exc:
            errors.append(f"{name}: {exc}")
            gitlink = None
        expected = r.get("gitlink_sha")
        results.append(
            (gitlink is not None and gitlink == expected,
             f"{name}: parent gitlink {gitlink} matches manifest {expected}")
        )
        if gitlink != expected:
            errors.append(f"{name}: parent-recorded gitlink {gitlink} != manifest {expected}")
        try:
            head = run_git(sub_root, "rev-parse", "HEAD")
        except RuntimeError as exc:
            errors.append(f"{name}: cannot resolve HEAD: {exc}")
            head = None
        results.append(
            (head is not None and head == expected,
             f"{name}: nested HEAD {head} equals parent gitlink {expected}")
        )
        if head != expected:
            errors.append(f"{name}: nested HEAD {head} != parent gitlink {expected}")
        clean = False
        try:
            clean = repo_is_clean(sub_root)
        except RuntimeError:
            clean = False
        results.append((clean, f"{name}: worktree clean"))
        if not clean:
            errors.append(f"{name}: worktree dirty (no canonical run allowed)")
        exists = commit_exists_locally(sub_root, expected) if expected else False
        results.append((exists, f"{name}: gitlink commit exists locally"))
        if not exists:
            errors.append(f"{name}: gitlink commit {expected} missing locally")

        # Locked status enforcement (offline; remote reachability is proven by
        # the separate clean-clone stage and recorded in the manifest — the
        # offline verifier only enforces the locked status value, fail-closed).
        reachability = r.get("remote_reachability")
        results.append(
            (reachability == "reachable",
             f"{name}: manifest remote_reachability locked to {reachability!r}")
        )
        if reachability != "reachable":
            errors.append(
                f"{name}: manifest remote_reachability is {reachability!r}, "
                "required 'reachable' (blocked/unknown status is fail-closed)"
            )
        man_clean = r.get("worktree_clean")
        results.append(
            (man_clean is True,
             f"{name}: manifest worktree_clean locked to {man_clean!r}")
        )
        if man_clean is not True:
            errors.append(f"{name}: manifest worktree_clean is {man_clean!r}, required True")
        if r.get("required", True) is not True:
            errors.append(f"{name}: required must be true for enforced repos")

    # 6. .gitmodules declares the same path and URL as the manifest.
    gmod_ok = True
    for r in repos:
        subpath = r.get("path")
        manifest_url = r.get("url")
        proc = subprocess.run(
            ["git", "config", "-f", str(root / ".gitmodules"), "--get",
             f"submodule.{subpath}.url"],
            capture_output=True, text=True, check=False,
        )
        declared = proc.stdout.strip() if proc.returncode == 0 else ""
        results.append(
            (declared == manifest_url,
             f"{subpath}: .gitmodules url {declared} matches manifest {manifest_url}")
        )
        if declared != manifest_url:
            errors.append(f"{subpath}: .gitmodules url {declared} != manifest url {manifest_url}")
            gmod_ok = False
    results.append((gmod_ok, ".gitmodules path/url entries agree with manifest"))

    # 7. Excluded artifacts must not be declared as identity evidence.
    excluded_ok = True
    for rel in source_files:
        if any(rel.startswith(p) for p in EXCLUDED_PREFIXES):
            excluded_ok = False
    results.append((excluded_ok, "no dataset/checkpoint/result/cache path used as identity evidence"))

    # 8. Explicit exclusion statement in the manifest.
    exclusion_ok = bool(manifest.get("excluded_artifacts"))
    results.append((exclusion_ok, "manifest declares explicitly excluded artifacts"))

    # 9. Clean/dirty requirement recorded.
    req = manifest.get("clean_dirty_requirement")
    results.append((req == "clean", f"manifest clean/dirty requirement: {req!r}"))

    for msg in errors:
        results.append((False, f"ERROR: {msg}"))
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=None,
        help="Repository root (default: parent of this script's directory)",
    )
    parser.add_argument(
        "--manifest",
        default="provenance/source_freeze_manifest.json",
        help="Manifest path relative to root (default: provenance/source_freeze_manifest.json)",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    manifest_path = root / args.manifest
    if not manifest_path.is_file():
        print(f"FATAL: manifest not found: {manifest_path}")
        return 2

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    results = verify_manifest(root, manifest)
    failed = [m for ok, m in results if not ok]
    for ok, msg in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {msg}")
    print(f"\nTOTAL: {len(results)} checks, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
