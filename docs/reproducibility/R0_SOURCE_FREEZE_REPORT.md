# STEP R0 — Source-Freeze Report

Audit date (UTC): 2026-08-15
Repo: `AHGR_MIL` @ `/home/minhtt/Gmmamba_ours`
Repair branch: `repair/r0-source-freeze-20260815`

## R0 VERDICT: BLOCKED

R0 does not PASS because two mandatory conditions cannot be satisfied without
external action and/or missing historical evidence:

1. **dsmil-wsi remote reachability — BLOCKED.** The parent-recorded gitlink
   `730d66bb…` is local-only. Upstream `github.com/binli123/dsmil-wsi.git`
   does not expose it, and no authorized fork under `minhmoidz` exists
   (verified: `https://github.com/minhmoidz/dsmil-wsi.git` returns 404). The
   clean-clone gate therefore fails for dsmil-wsi: `fatal: upload-pack: not
   our ref 730d66bb…`.
2. **Checkpoint-source identity — UNVERIFIED.** Historical
   `results/canonical/**/provenance.yaml` records `git_meta_dirty=true` with
   no diff/config/split hash, so the exact checkpoint-generating source cannot
   be reconstructed byte-for-byte.

Everything else in R0 is repaired and verified: both gitlinks exist locally,
Meta_Ours is fully recoverable from the authorized remote, the parent is now
transparent about its dependency graph, and an offline fail-closed verifier +
contract tests are committed.

## CHANGES MADE

| Change | Detail |
|---|---|
| `.gitmodules` added | Declares `Meta_Ours` → `https://github.com/minhmoidz/Meta_Ours.git` (branch `repair/r0-source-freeze-20260815`) and `dsmil-wsi` → `https://github.com/binli123/dsmil-wsi.git` |
| Meta_Ours gitlink updated | `6779549d2…` → `2fe4f41be…` (recovered clean snapshot) |
| dsmil-wsi gitlink kept | Remains `730d66bb68…` (recorded SHA; intentionally NOT silently replaced) |
| `provenance/source_freeze_manifest.json` | Deterministic manifest: gitlink→branch mapping, SHA256 of source/config/test files, canonical facts, checkpoint-source identity, blocked items |
| `scripts/verify_source_freeze.py` | Offline, fail-closed verifier (no datasets, no network, no training/eval imports) |
| `tests/test_source_freeze.py` | 18 contract tests implementing the required 9 contracts |
| `docs/reproducibility/R0_PREFLIGHT.md` | Pre-repair evidence |
| This report | R0 outcome + evidence |

## FORENSIC SOURCE FINDINGS

- Parent `AHGR_MIL` records exactly two gitlinks (`Meta_Ours`, `dsmil-wsi`); no `.gitmodules` existed before R0; no nested gitlinks inside Meta_Ours.
- `Meta_Ours@6779549…` **exists locally** (HEAD of `w8yi-suite`, parent `90d3ba3…`, authored 2026-07-08). Before R0 it was NOT on the remote (`origin/w8yi-suite` was 1 commit behind).
- `dsmil-wsi@730d66bb…` **exists locally**, 1 commit ahead of `origin/master` (`80465ed5…`). The recorded SHA was never on the upstream remote.
- Meta_Ours worktree was dirty (6 modified + 9 untracked source files; no binaries/datasets). Credential scan clean (only argparse false positive).
- Canonical split = TCGA-Lung, 1043 slides / 946 patients, patient-stratified 5-fold; `CHECKSUMS.md5` verified; obsolete 647-slide split must not be used.

## COMMITS AND BRANCHES

| Repo | Branch | SHA | Note |
|---|---|---|---|
| AHGR_MIL (parent) | `repair/r0-source-freeze-20260815` | `a463270a…` (HEAD) | Pushed to `git@github.com:minhmoidz/AHGR_MIL.git` |
| AHGR_MIL (parent) | — | `b4b29c5…` | R0 freeze commit |
| Meta_Ours | `repair/r0-source-freeze-20260815` | `2fe4f41be…` | Recovered snapshot (clean), pushed to Meta_Ours remote |
| Meta_Ours | `archive/r0-recorded-meta-ours-6779549` | `6779549d…` | Historical recorded SHA preserved, pushed to Meta_Ours remote |
| dsmil-wsi | `repair/r0-source-freeze-20260815` | `15d93bd3…` | Local-only; preserves dirty `run_esca_uni.py` variant |
| dsmil-wsi | `archive/r0-recorded-dsmil-730d66bb` | `730d66bb…` | Local-only archive branch |

## TESTS RUN

```
$ python -m pytest tests/test_source_freeze.py -q
18 passed in 1.85s
```

Covers the required contracts: manifest declares all parent gitlinks (ls-tree match), SHA256 source verification, dirty-parent detection, dirty/missing/mismatched nested repo detection, non-zero exit + FAIL lines, no-dataset/no-network/no-import static audit, forbidden-path refusal, and real-manifest schema/link checks.

## CLEAN-CLONE EVIDENCE

Performed in `/tmp/opencode/cleanclone/parent` (shallow clone of the pushed repair branch):

```
$ git clone --depth 1 --branch repair/r0-source-freeze-20260815 https://github.com/minhmoidz/AHGR_MIL.git
HEAD = a463270a123e91e7807a923b365c96886c7ce7aa

$ git submodule init        → both submodules registered
$ git submodule update --init --depth 1 Meta_Ours
  → checked out 2fe4f41be38d62447e9681e66ec2eb170c3a2944   (OK)

$ git submodule update --init --depth 1 dsmil-wsi
  → fatal: upload-pack: not our ref 730d66bb…  (BLOCKED, exit 128)
```

`Meta_Ours` fully resolves and its verifier checks pass in the clean clone.
`dsmil-wsi` cannot resolve at the recorded SHA from the authorized upstream.

## CHECKPOINT-SOURCE IDENTITY

**UNVERIFIED.** `provenance.yaml` (`results/canonical/**`) records
`git_root_sha=3edb5bc…`, `git_meta_sha=6779549…`, `git_meta_dirty=true`, plus
only `sha256_IMM_py` and `sha256_vendored_bimamba_py` — no diff hash, no config
hash, no split hash. Because the generating worktree was dirty, byte-for-byte
source reconstruction is impossible. Future runs MUST use the frozen clean
snapshot `2fe4f41` and record config+split hashes to make identity VERIFIED.

## NO-TEST / NO-GPU / NO-DATASET CONFIRMATION

No model was trained, no inference run, no GPU job launched, no dataset,
feature-bag, checkpoint, or TEST artifact was read or modified during R0. Only
git metadata, config yaml, split CSV metadata, and provenance metadata were
read. All verifier/test code is offline and fail-closed by construction.

## REMAINING BLOCKERS (exact human commands to unblock)

1. **dsmil-wsi gitlink `730d66bb…` remote reachability.** No action taken on
   behalf of third-party repo. To unblock, the human must:
   ```bash
   # 1. Fork github.com/binli123/dsmil-wsi under minhmoidz (web UI)
   # 2. Push the preserved snapshots to the fork
   git clone https://github.com/minhmoidz/dsmil-wsi.git fork
   cd fork
   git fetch <local-dsmil-wsi-path> 15d93bd34389cebe268e9c33b6e9a0ac61e273b8 \
       730d66bb68ff0b4695e7645335a84b042e2fac93
   git push origin 15d93bd34389cebe268e9c33b6e9a0ac61e273b8:refs/heads/repair/r0-source-freeze-20260815
   git push origin 730d66bb68ff0b4695e7645335a84b042e2fac93:refs/heads/archive/r0-recorded-dsmil-730d66bb
   # 3. Update .gitmodules url + parent gitlink to the reachable snapshot, commit, push
   # 4. Re-run clean-clone verification
   ```
2. **Checkpoint-source identity UNVERIFIED.** Upgrade by re-running the
   canonical pipeline from frozen snapshot `2fe4f41` with full provenance
   hashing (config + split + diff-free source), then re-audit.

## FILES CHANGED (parent branch `repair/r0-source-freeze-20260815`)

- `A .gitmodules`
- `M Meta_Ours` (gitlink `6779549…` → `2fe4f41…`)
- `A provenance/source_freeze_manifest.json`
- `A scripts/verify_source_freeze.py`
- `A tests/test_source_freeze.py`
- `A docs/reproducibility/R0_PREFLIGHT.md`
- `A docs/reproducibility/R0_SOURCE_FREEZE_REPORT.md`

Nested (pre-pushed, see table above): `Meta_Ours` repair/archive branches on
`git@github.com:minhmoidz/Meta_Ours.git`; `dsmil-wsi` repair/archive branches
local-only.