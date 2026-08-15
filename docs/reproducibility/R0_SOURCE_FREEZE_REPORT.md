# STEP R0 / R0B — Source-Freeze Report

Audit date (UTC): 2026-08-15
Repo: `AHGR_MIL` @ `/home/minhtt/Gmmamba_ours`
Repair branch: `repair/r0-source-freeze-20260815`

## R0 VERDICT: PASS FOR FUTURE DEVELOPMENT

## HISTORICAL CHECKPOINT-SOURCE IDENTITY: UNVERIFIED

Both parent gitlinks are now reachable from authorized remotes and the full
recursive dependency graph resolves from a fresh clean clone. The only
remaining limitation is the permanently disclosed UNVERIFIED historical
checkpoint-source identity (see below); it is not a repairable R0 source
blocker and does not authorize a TEST rerun during code repair.

Pre-report implementation snapshots in this branch (`b4b29c5…`, `a463270…`,
`2812d13…`) are implementation snapshots, NOT the final branch HEAD. The true
final branch HEAD is reported in the R0B agent response after the last push.

## CHANGES MADE

| Change | Detail |
|---|---|
| `.gitmodules` added/updated | `Meta_Ours` → `https://github.com/minhmoidz/Meta_Ours.git` (branch `repair/r0-source-freeze-20260815`); `dsmil-wsi` → `https://github.com/minhmoidz/dsmil-wsi.git` (branch `repair/r0-source-freeze-20260815`) |
| Meta_Ours gitlink updated | `6779549d2…` → `2fe4f41be…` (recovered clean snapshot) |
| dsmil-wsi gitlink updated | `730d66bb68…` → `15d93bd343…` (recovered clean snapshot) |
| Authorized fork | `https://github.com/minhmoidz/dsmil-wsi.git` created (parent `binli123/dsmil-wsi`) |
| `provenance/source_freeze_manifest.json` | Deterministic manifest: gitlink→branch mapping, SHA256 of source/config/test files, canonical facts, checkpoint-source identity, reachability status |
| `scripts/verify_source_freeze.py` | Offline, fail-closed verifier (no datasets, no network, no training/eval imports) |
| `tests/test_source_freeze.py` | 23 contract tests (18 from R0 + 4 R0B + real-manifest checks) |
| `docs/reproducibility/R0_PREFLIGHT.md` | Pre-repair evidence |
| This report | R0/R0B outcome + evidence |

## FORENSIC SOURCE FINDINGS

- Parent `AHGR_MIL` records exactly two gitlinks (`Meta_Ours`, `dsmil-wsi`); no `.gitmodules` existed before R0; no nested gitlinks inside Meta_Ours.
- `Meta_Ours@6779549…` **exists locally** (HEAD of `w8yi-suite`, parent `90d3ba3…`, authored 2026-07-08). Preserved on `archive/r0-recorded-meta-ours-6779549`.
- `dsmil-wsi@730d66bb…` **exists locally**, 1 commit ahead of upstream `master` (`80465ed5…`). Preserved on `archive/r0-recorded-dsmil-730d66bb`.
- Meta_Ours worktree was dirty (6 modified + 9 untracked source files; no binaries/datasets). Credential scan clean (only argparse false positive).
- Canonical split = TCGA-Lung, 1043 slides / 946 patients, patient-stratified 5-fold; `CHECKSUMS.md5` verified; obsolete 647-slide split must not be used.

## COMMITS AND BRANCHES

| Repo | Branch | SHA | Note |
|---|---|---|---|
| AHGR_MIL (parent) | `repair/r0-source-freeze-20260815` | R0B final (see agent response) | Pushed to `git@github.com:minhmoidz/AHGR_MIL.git` |
| Meta_Ours | `repair/r0-source-freeze-20260815` | `2fe4f41be…` | Recovered snapshot (clean), pushed to Meta_Ours remote |
| Meta_Ours | `archive/r0-recorded-meta-ours-6779549` | `6779549d…` | Historical recorded SHA preserved, pushed |
| dsmil-wsi | `repair/r0-source-freeze-20260815` | `15d93bd343…` | Recovered clean snapshot, pushed to fork |
| dsmil-wsi | `archive/r0-recorded-dsmil-730d66bb` | `730d66bb68…` | Historical recorded SHA preserved, pushed to fork |

## DSMIL REMOTE RECOVERY (R0B)

- Fork created via authenticated `gh` (account `minhmoidz`): `minhmoidz/dsmil-wsi`, isFork=true, parent `binli123/dsmil-wsi`, default branch `master`, admin+push permissions.
- Push (no force, non-main branches only), verified via read-only `git ls-remote`:
  - `730d66bb68ff0b4695e7645335a84b042e2fac93` → `refs/heads/archive/r0-recorded-dsmil-730d66bb`
  - `15d93bd34389cebe268e9c33b6e9a0ac61e273b8` → `refs/heads/repair/r0-source-freeze-20260815`
  - `master` untouched at `80465ed534ac49b5e550833da56c27936f0b9440`
- Both local dsmil commits inspected: single source file (`run_esca_uni.py`, label smoothing / patient_id / joint selection changes), no secrets, datasets, checkpoints, caches, generated outputs, or large files.
- `origin` remote in the local dsmil checkout preserved as upstream `binli123/dsmil-wsi`; `freeze-fork` remote added for `minhmoidz/dsmil-wsi`.

## TESTS RUN

```
$ python -m pytest tests/test_source_freeze.py -q
23 passed
```

Covers: manifest declares all parent gitlinks (ls-tree match), SHA256 source verification, dirty-parent detection, dirty/missing/mismatched nested repo detection, non-zero exit + FAIL lines, no-dataset/no-network/no-import static audit, forbidden-path refusal, R0B contracts (required-repo rejects BLOCKED remote status; required-repo rejects manifest-dirty status; .gitmodules url matches manifest; recovered dsmil gitlink + source hash consistent), and real-manifest schema/link checks.

## CLEAN-CLONE EVIDENCE

Performed in a fresh temporary directory `/tmp/opencode/cleanclone-r0b` (new, not reused):

```
$ git clone --depth 1 --branch repair/r0-source-freeze-20260815 https://github.com/minhmoidz/AHGR_MIL.git
$ git submodule init && git submodule update --init --recursive --depth 1
  Meta_Ours  -> 2fe4f41be38d62447e9681e66ec2eb170c3a2944   (OK)
  dsmil-wsi  -> 15d93bd34389cebe268e9c33b6e9a0ac61e273b8   (OK)
$ python scripts/verify_source_freeze.py --root .
  exit 0 (all checks PASS)
$ git status --porcelain   -> empty for parent and both nested worktrees
```

## CHECKPOINT-SOURCE IDENTITY

**UNVERIFIED** (permanent, honestly disclosed). Historical
`results/canonical/**/provenance.yaml` records `git_root_sha=3edb5bc…`,
`git_meta_sha=6779549…`, `git_meta_dirty=true`, plus only `sha256_IMM_py` and
`sha256_vendored_bimamba_py` — no diff hash, no config hash, no split hash.
Because the generating worktree was dirty, byte-for-byte reconstruction is
impossible. Old canonical checkpoints cannot be certified byte-for-byte; they
remain historical evidence only. Future runs from the clean frozen source MUST
record full config+split+source hashes so checkpoint-source identity becomes
VERIFIED. This limitation does not authorize a TEST rerun during code repair.

## NO-TEST / NO-GPU / NO-DATASET CONFIRMATION

No model was trained, no inference run, no GPU job launched, no dataset,
feature-bag, checkpoint, or TEST artifact was read or modified during R0/R0B.
Only git metadata, config yaml, split CSV metadata, provenance metadata, and
the two dsmil-wsi commit objects were read. All verifier/test code is offline
and fail-closed by construction.

## FILES CHANGED (parent branch `repair/r0-source-freeze-20260815`)

- `A .gitmodules` (updated in R0B: dsmil-wsi fork URL + branch)
- `M Meta_Ours` (gitlink `6779549…` → `2fe4f41…`)
- `M dsmil-wsi` (gitlink `730d66bb…` → `15d93bd…`)
- `A provenance/source_freeze_manifest.json` (updated in R0B: reachable status)
- `A scripts/verify_source_freeze.py` (strengthened in R0B)
- `A tests/test_source_freeze.py` (23 tests in R0B)
- `A docs/reproducibility/R0_PREFLIGHT.md`
- `A docs/reproducibility/R0_SOURCE_FREEZE_REPORT.md`