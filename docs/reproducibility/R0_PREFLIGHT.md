# STEP R0 — Source-Freeze Preflight Evidence

Audit date (UTC): 2026-08-15
Repo: `AHGR_MIL` @ `/home/minhtt/Gmmamba_ours`

## 1. Scope

R0 verifies the source dependency graph is recoverable/auditable from a clean
clone: every parent-recorded gitlink SHA exists locally, can be preserved on an
authorized remote branch, and Meta_Ours source is clean or explicitly frozen.
No test/GPU/dataset access occurred.

## 2. Repository topology

| Repo | Remote | HEAD (pre-repair) | Branch |
|---|---|---|---|
| parent (AHGR_MIL) | `git@github.com:minhmoidz/AHGR_MIL.git` | `84b92d38b71cc43999dc9848e11f7618ab3c4466` | `audit/sensitivity-diagnostic-gate` |
| `Meta_Ours` (nested) | `https://github.com/minhmoidz/Meta_Ours.git` | `6779549d2c994fd88d973fbb097cd99d9e0817dd` (recorded gitlink) | `w8yi-suite` (1 ahead of origin) |
| `dsmil-wsi` (nested) | `https://github.com/binli123/dsmil-wsi.git` | `730d66bb68ff0b4695e7645335a84b042e2fac93` (recorded gitlink) | local-only, 1 ahead of origin/master |

Parent records exactly two gitlinks: `Meta_Ours` (160000) and `dsmil-wsi` (160000).
No `.gitmodules` file existed before R0. No nested gitlinks inside `Meta_Ours`.

## 3. Gitlink object existence (local)

- `Meta_Ours` gitlink `6779549d…` — **exists locally**, is HEAD of `w8yi-suite`, parent commit `90d3ba3e…`, authored 2026-07-08 by Claude. Remote `origin/w8yi-suite` was at `90d3ba3e…` (1 commit behind), so the recorded SHA was NOT reachable from the remote before R0.
- `dsmil-wsi` gitlink `730d66bb…` — **exists locally**, 1 commit ahead of `origin/master` (`80465ed5…`). The recorded SHA was NOT reachable from upstream `binli123/dsmil-wsi`.

## 4. Remote reachability (verified, non-guessed)

- `git@github.com:minhmoidz/Meta_Ours.git` — **authorized** (SSH as `minhmoidz`); HTTPS ls-remote also OK.
- `git@github.com:minhmoidz/AHGR_MIL.git` — parent, reachable.
- `https://github.com/binli123/dsmil-wsi.git` — upstream repo of original DS-MIL author `binli123`. The recorded SHA `730d66bb…` is **not** exposed there, and `https://github.com/minhmoidz/dsmil-wsi.git` returns 404 (no fork). **No authorized remote can host the recorded dsmil-wsi SHA.**

## 5. Meta_Ours dirty state (pre-repair)

Worktree contained:
- 6 modified tracked files: `core_ours.py`, `models/AHGR_module.py`, `run_ours.py`, `tests/run_p0_verify.py`, `tests/smoke_test_hier.py`, `utils/createmode.py`
- 9 untracked source files: `models/calibration_loss.py`, `models/focal_loss.py`, `models/grace.py`, `predict_candidate_e_fold.py`, `tests/test_candidate_e_calibration.py`, `tests/test_candidate_e_trainer_contract.py`, `tests/test_grace_loss.py`, `train_candidate_e_fold.py`, `utils/canonical_grouping.py`
- No data/checkpoint/binaries in the worktree.

Credential scan of all staged files: only argparse `--mask-ratio type=` false positive; no secrets.

## 6. Canonical facts (verified, not recomputed)

- Dataset: TCGA-Lung, **1043 slides / 946 patients**, patient-stratified 5-fold.
- `splits/canonical/TCGA-Lung/` contains 5215 rows; `CHECKSUMS.md5` verified OK (fold_0..fold_4).
- Obsolete `splits/TCGA-Lung/` (647-slide split) must not be used.
- Canonical config hashes: hier `c8286e74…46bd`, ier `8c0e3eec…09d9`; `CANONICAL_PROTOCOL.md` md5 `888d4fea…ec99`.
- Frozen protocol: seed 42, AdamW, lr 1e-4, wd 1e-5, epochs 100, early stopping ≈ 20, label smoothing 0.

## 7. Checkpoint-source identity

`results/canonical/**/provenance.yaml` records `git_root_sha=3edb5bc…`, `git_meta_sha=6779549…`, `git_meta_dirty=true`, and only `sha256_IMM_py` / `sha256_vendored_bimamba_py`. **No diff/config/split hash** exists. Because `git_meta_dirty=true`, the recorded checkpoints were produced from a dirty worktree that cannot be reconstructed byte-for-byte → checkpoint-source identity **UNVERIFIED**.

## 8. Blocked items (not guessed, not weakened)

1. `dsmil-wsi` recorded SHA `730d66bb…` cannot be preserved on any authorized remote (upstream not writable, no fork exists). Clean-clone gate for dsmil-wsi = **BLOCKED** until a human creates a fork and pushes the preserved snapshot.
2. Checkpoint-source identity **UNVERIFIED** (historical provenance lacks diff hash).

## 9. Exact evidence captured

All `git ls-remote`, `git rev-parse`, `git status --porcelain=v2 --branch`, and `git ls-tree` outputs used for this preflight were captured verbatim during the audit session and are preserved in the session transcript.