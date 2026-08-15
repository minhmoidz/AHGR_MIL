"""R0 source-freeze contract tests (offline, hermetic, no GPU/dataset/TEST access).

These tests build throwaway git fixtures under tmp_path and run the offline
verifier against them. They never touch datasets, feature bags, checkpoints,
predictions, or TEST artifacts, and never import training/evaluation code.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_PATH = REPO_ROOT / "scripts" / "verify_source_freeze.py"
MANIFEST_PATH = REPO_ROOT / "provenance" / "source_freeze_manifest.json"


# --------------------------------------------------------------------------
# Fixture helpers
# --------------------------------------------------------------------------

def git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"
    return proc.stdout.strip()


def git_fail(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False
    )


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_nested_repo(parent: Path, name: str, content: str = "src v1\n") -> str:
    """Create an initialized nested repo with one commit; return its HEAD sha."""
    nested = parent / name
    nested.mkdir()
    git(nested, "init", "-q", "-b", "main")
    git(nested, "config", "user.email", "test@example.com")
    git(nested, "config", "user.name", "Test")
    (nested / "file.txt").write_text(content)
    git(nested, "add", "file.txt")
    git(nested, "commit", "-q", "-m", "init")
    return git(nested, "rev-parse", "HEAD")


def make_fixture(tmp_path: Path, nested_shas: dict[str, str]) -> Path:
    """Build a parent repo with gitlinks for each nested repo in nested_shas.

    Returns the parent root path. The nested repos are committed inside the
    parent as gitlinks pointing at their current HEAD.
    """
    parent = tmp_path / "parent"
    parent.mkdir()
    git(parent, "init", "-q", "-b", "main")
    git(parent, "config", "user.email", "test@example.com")
    git(parent, "config", "user.name", "Test")
    for name in nested_shas:
        make_nested_repo(parent, name)
        git(parent, "add", name)
    git(parent, "commit", "-q", "-m", "add gitlinks")
    return parent


def actual_gitlinks(parent: Path) -> dict[str, str]:
    """Return {path: sha} for every gitlink the parent HEAD records (ls-tree)."""
    out = git(parent, "ls-tree", "-r", "HEAD")
    links = {}
    for line in out.splitlines():
        if not line.startswith("160000"):
            continue
        parts = line.split()
        sha = parts[2]
        path = line.split("\t", 1)[1]
        links[path] = sha
    return links


def make_manifest(root: Path, nested_shas: dict[str, str], files: dict[str, str]) -> Path:
    """Write provenance/source_freeze_manifest.json into root; return its path."""
    repos = [
        {
            "path": name,
            "url": "https://example.invalid/mirror/%s.git" % name,
            "gitlink_sha": sha,
            "required": True,
            "remote_reachability": "reachable",
            "worktree_clean": True,
        }
        for name, sha in nested_shas.items()
    ]
    manifest = {
        "schema_version": "1.0",
        "parent": {"repository_url": "https://example.invalid/mirror/parent.git"},
        "repositories": repos,
        "source_files": {rel: sha256_of(root / rel) for rel, _ in files.items()},
        "excluded_artifacts": [
            "data/", "data_cache/", "results/", "checkpoints/", "splits/",
            "features/", "TEST", "test_bags", "predictions", "cache/", "tmp/",
            "logs/", "diagnostics/",
        ],
        "clean_dirty_requirement": "clean",
    }
    manifest_dir = root / "provenance"
    manifest_dir.mkdir(exist_ok=True)
    mp = manifest_dir / "source_freeze_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    gm = root / ".gitmodules"
    gm_lines = []
    for name, sha in nested_shas.items():
        gm_lines.append(f"[submodule \"{name}\"]")
        gm_lines.append(f"\tpath = {name}")
        gm_lines.append(f"\turl = https://example.invalid/mirror/{name}.git")
    gm.write_text("\n".join(gm_lines) + "\n")
    git(root, "add", ".gitmodules")
    git(root, "add", "provenance/source_freeze_manifest.json")
    git(root, "commit", "-q", "-m", "add source-freeze manifest")
    return mp


def run_verifier(main_path: str, root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, main_path, "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


# --------------------------------------------------------------------------
# 1. Contract: expected_repositories includes every gitlink the parent records
# --------------------------------------------------------------------------

def test_manifest_declares_all_parent_gitlinks(tmp_path):
    nested_shas = {"Meta_Ours": None}
    parent = make_fixture(tmp_path, nested_shas)
    actual = actual_gitlinks(parent)
    manifest = make_manifest(parent, {n: actual[n] for n in actual}, {})
    declared = {r["path"] for r in json.loads(manifest.read_text())["repositories"]}
    assert actual.keys() == declared, f"manifest missing: {set(actual) - declared}"


def test_manifest_gitlink_shas_match_ls_tree(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    manifest = make_manifest(parent, {n: actual[n] for n in actual}, {})
    for repo in json.loads(manifest.read_text())["repositories"]:
        assert repo["gitlink_sha"] == actual[repo["path"]]


def test_ls_tree_non_recursive_matches_manifest_exactly(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    out = git(parent, "ls-tree", "HEAD")
    links = {
        line.split("\t", 1)[1]: line.split()[2]
        for line in out.splitlines()
        if line.startswith("160000")
    }
    assert links == actual


# --------------------------------------------------------------------------
# 2. Contract: verifier passes on a clean, consistent fixture
# --------------------------------------------------------------------------

def test_verifier_passes_on_clean_fixture(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    files = {"Meta_Ours/file.txt": "src v1\n"}
    make_manifest(parent, {n: actual[n] for n in actual}, files)
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode == 0, result.stdout + result.stderr


def test_verifier_main_exit_zero(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode == 0


# --------------------------------------------------------------------------
# 3. Contract: source/config/test files match their SHA256 values
# --------------------------------------------------------------------------

def test_verifier_rejects_tampered_source_file(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    files = {"Meta_Ours/file.txt": "src v1\n"}
    make_manifest(parent, {n: actual[n] for n in actual}, files)
    (parent / "Meta_Ours" / "file.txt").write_text("TAMPERED\n")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "SHA256 mismatch" in result.stdout


# --------------------------------------------------------------------------
# 4. Contract: verifier detects a dirty parent
# --------------------------------------------------------------------------

def test_verifier_rejects_dirty_parent(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    (parent / "untracked.txt").write_text("dirty")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "dirty" in result.stdout.lower()


# --------------------------------------------------------------------------
# 5. Contract: verifier detects a dirty required nested repo
# --------------------------------------------------------------------------

def test_verifier_rejects_dirty_nested_repo(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    (parent / "Meta_Ours" / "dirty.txt").write_text("dirty")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "worktree dirty" in result.stdout


# --------------------------------------------------------------------------
# 6. Contract: verifier detects a missing required nested repo
# --------------------------------------------------------------------------

def test_verifier_rejects_missing_nested_repo(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    import shutil
    shutil.rmtree(parent / "Meta_Ours")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "not initialized" in result.stdout


# --------------------------------------------------------------------------
# 7. Contract: verifier detects a mismatched nested HEAD vs parent gitlink
# --------------------------------------------------------------------------

def test_verifier_rejects_nested_head_mismatch(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    nested = parent / "Meta_Ours"
    (nested / "file.txt").write_text("changed\n")
    git(nested, "add", "file.txt")
    git(nested, "commit", "-q", "-m", "advance")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "nested HEAD" in result.stdout


# --------------------------------------------------------------------------
# 8. Contract: non-zero exit code + non-zero-exit warning on any mismatch
# --------------------------------------------------------------------------

def test_verifier_exit_nonzero_on_any_mismatch(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    git(parent, "commit", "-q", "--allow-empty", "-m", "bump parent")
    # parent gitlink now stale vs its own previous ls-tree? Keep consistent:
    # instead force mismatch by removing nested dir
    import shutil
    shutil.rmtree(parent / "Meta_Ours")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "FAIL" in result.stdout


def test_verifier_prints_fail_lines_and_summary(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    make_manifest(parent, {n: actual[n] for n in actual}, {})
    (parent / "untracked.txt").write_text("dirty")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "[FAIL]" in result.stdout
    assert "TOTAL" in result.stdout


# --------------------------------------------------------------------------
# 8b. R0B contracts: locked reachability/clean status, .gitmodules agreement,
#     recovered gitlink + source-hash consistency
# --------------------------------------------------------------------------

def write_manifest_with(root: Path, nested_shas: dict[str, str],
                        overrides: dict[str, dict] | None = None) -> Path:
    """Write a manifest where per-repo entries can be overridden (e.g. to set a
    BLOCKED reachability or dirty manifest status) so the verifier must fail."""
    overrides = overrides or {}
    repos = []
    for name, sha in nested_shas.items():
        entry = {
            "path": name,
            "url": "https://example.invalid/mirror/%s.git" % name,
            "gitlink_sha": sha,
            "required": True,
            "remote_reachability": "reachable",
            "worktree_clean": True,
        }
        entry.update(overrides.get(name, {}))
        repos.append(entry)
    manifest = {
        "schema_version": "1.0",
        "repositories": repos,
        "source_files": {},
        "excluded_artifacts": [
            "data/", "data_cache/", "results/", "checkpoints/", "splits/",
            "features/", "TEST", "test_bags", "predictions", "cache/", "tmp/",
            "logs/", "diagnostics/",
        ],
        "clean_dirty_requirement": "clean",
    }
    md = root / "provenance"
    md.mkdir(exist_ok=True)
    mp = md / "source_freeze_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    gm = root / ".gitmodules"
    gm_lines = []
    for name, sha in nested_shas.items():
        gm_lines.append(f"[submodule \"{name}\"]")
        gm_lines.append(f"\tpath = {name}")
        gm_lines.append(f"\turl = https://example.invalid/mirror/{name}.git")
    gm.write_text("\n".join(gm_lines) + "\n")
    git(root, "add", ".gitmodules", "provenance/source_freeze_manifest.json")
    git(root, "commit", "-q", "-m", "write manifest + gitmodules")
    return mp


def test_required_repo_rejects_blocked_remote_status(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    write_manifest_with(parent, actual, overrides={
        "Meta_Ours": {"remote_reachability": "BLOCKED"},
    })
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "remote_reachability" in result.stdout


def test_required_repo_rejects_manifest_dirty_status(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    write_manifest_with(parent, actual, overrides={
        "Meta_Ours": {"worktree_clean": False},
    })
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "worktree_clean" in result.stdout


def test_gitmodules_url_matches_manifest(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    write_manifest_with(parent, actual)
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode == 0
    assert ".gitmodules url" in result.stdout
    assert "[PASS]" in result.stdout


def test_gitmodules_url_mismatch_is_rejected(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    write_manifest_with(parent, actual)
    # tamper with .gitmodules URL so it disagrees with the manifest
    gm = parent / ".gitmodules"
    gm.write_text(gm.read_text().replace("example.invalid", "other.invalid"))
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert ".gitmodules url" in result.stdout
    assert "!=" in result.stdout


def test_recovered_dsmil_gitlink_and_source_hash_are_consistent(tmp_path):
    # Simulates the R0B dsmil-wsi recovery: parent gitlink points at the
    # recovered snapshot commit, checked-out source matches its blob hash, and
    # the manifest records gitlink + hash for the same snapshot.
    parent = make_fixture(tmp_path, {"dsmil-wsi": None})
    actual = actual_gitlinks(parent)
    nested = parent / "dsmil-wsi"
    # recovered snapshot: amend a source file and commit it
    (nested / "run_esca_uni.py").write_text("recovered source v2\n")
    git(nested, "add", "run_esca_uni.py")
    git(nested, "commit", "-q", "-m", "recovered snapshot")
    recovered = git(nested, "rev-parse", "HEAD")
    # parent records the recovered snapshot as the new gitlink
    git(parent, "add", "dsmil-wsi")
    git(parent, "commit", "-q", "-m", "repoint gitlink at recovered snapshot")
    actual = actual_gitlinks(parent)
    assert actual["dsmil-wsi"] == recovered
    manifest = {
        "schema_version": "1.0",
        "repositories": [{
            "path": "dsmil-wsi",
            "url": "https://example.invalid/mirror/dsmil-wsi.git",
            "recorded_gitlink_sha": "0" * 40,
            "recovered_snapshot_sha": recovered,
            "gitlink_sha": recovered,
            "required": True,
            "remote_reachability": "reachable",
            "worktree_clean": True,
        }],
        "source_files": {"dsmil-wsi/run_esca_uni.py": sha256_of(nested / "run_esca_uni.py")},
        "excluded_artifacts": [
            "data/", "data_cache/", "results/", "checkpoints/", "splits/",
            "features/", "TEST", "test_bags", "predictions", "cache/", "tmp/",
            "logs/", "diagnostics/",
        ],
        "clean_dirty_requirement": "clean",
    }
    md = parent / "provenance"
    md.mkdir(exist_ok=True)
    (md / "source_freeze_manifest.json").write_text(json.dumps(manifest, indent=2))
    gm = parent / ".gitmodules"
    gm.write_text("[submodule \"dsmil-wsi\"]\n\tpath = dsmil-wsi\n\t"
                  "url = https://example.invalid/mirror/dsmil-wsi.git\n")
    git(parent, "add", ".gitmodules", "provenance/source_freeze_manifest.json")
    git(parent, "commit", "-q", "-m", "manifest + gitmodules")
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode == 0, result.stdout
    assert f"nested HEAD {recovered}" in result.stdout


# --------------------------------------------------------------------------
# 9. Contract: verifier never accesses dataset/test/cache/checkpoint paths and
#    never imports training/eval code (static audit + runtime file guard)
# --------------------------------------------------------------------------

EXCLUDED = [
    "data/", "data_cache/", "results/", "checkpoints/", "splits/", "features/",
    "TEST", "test_bags", "predictions", "cache/", "tmp/", "logs/", "diagnostics/",
]


def test_verifier_source_declares_exclusions():
    src = VERIFIER_PATH.read_text()
    for prefix in EXCLUDED:
        assert prefix in src, f"verifier missing exclusion {prefix!r}"


def test_verifier_never_imports_project_code():
    src = VERIFIER_PATH.read_text()
    forbidden = ["import core_ours", "from core_ours", "import torch", "import models",
                 "import train_candidate", "from train_candidate", "import predict_candidate"]
    for token in forbidden:
        assert token not in src, f"verifier imports project code: {token!r}"


def test_verifier_has_no_network_code():
    src = VERIFIER_PATH.read_text()
    for token in ["import socket", "import requests", "import urllib", "http://", "https://"]:
        assert token not in src, f"verifier contains network call: {token!r}"


def test_verifier_refuses_excluded_source_files(tmp_path):
    parent = make_fixture(tmp_path, {"Meta_Ours": None})
    actual = actual_gitlinks(parent)
    # manifest listing a dataset path as identity evidence must be rejected
    repos = [
        {"path": name, "url": "https://example.invalid/mirror/%s.git" % name,
         "gitlink_sha": sha, "required": True}
        for name, sha in actual.items()
    ]
    manifest = {
        "schema_version": "1.0",
        "repositories": repos,
        "source_files": {"TEST/something.bin": "0" * 64},
        "excluded_artifacts": EXCLUDED,
        "clean_dirty_requirement": "clean",
    }
    md = parent / "provenance"
    md.mkdir(exist_ok=True)
    (md / "source_freeze_manifest.json").write_text(json.dumps(manifest))
    result = run_verifier(str(VERIFIER_PATH), parent)
    assert result.returncode != 0
    assert "forbidden path" in result.stdout


# --------------------------------------------------------------------------
# Real-manifest sanity (hermetic, read-only on the repository)
# --------------------------------------------------------------------------

def test_real_manifest_schema_is_valid():
    if not MANIFEST_PATH.is_file():
        pytest.skip("manifest not yet generated")
    manifest = json.loads(MANIFEST_PATH.read_text())
    assert manifest["schema_version"] == "1.0"
    assert manifest["clean_dirty_requirement"] == "clean"
    assert manifest["excluded_artifacts"]
    assert len(manifest["repositories"]) >= 1
    for repo in manifest["repositories"]:
        assert repo["path"]
        assert repo["url"].startswith("https://")
        assert repo["gitlink_sha"]


def test_real_manifest_matches_parent_gitlinks():
    if not MANIFEST_PATH.is_file():
        pytest.skip("manifest not yet generated")
    manifest = json.loads(MANIFEST_PATH.read_text())
    out = git(REPO_ROOT, "ls-tree", "-r", "HEAD")
    links = {}
    for line in out.splitlines():
        if line.startswith("160000"):
            parts = line.split()
            links[line.split("\t", 1)[1]] = parts[2]
    declared = {r["path"]: r["gitlink_sha"] for r in manifest["repositories"]}
    assert declared == links, (
        "manifest gitlinks differ from parent HEAD: "
        f"only-in-manifest={set(declared) - set(links)} "
        f"only-in-parent={set(links) - set(declared)}"
    )
