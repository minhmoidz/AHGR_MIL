# R2A REPORT — Canonical slide-bag loading, coordinate KMeans grouping, subbag shapes, versioned grouping cache

- **Step:** R2A — deterministic, fail-closed input grouping + grouping-cache reuse (code-only, synthetic tests, no feature access)
- **Branch:** parent `repair/r2a-input-grouping-cache-20260815` / submodule `Meta_Ours` `repair/r2a-input-grouping-cache-20260815`
- **Base:** parent `0a73e20f26bdc038ead5f3d00e3a50bdf27e7895` (R1 final, frozen); `Meta_Ours` `2fe4f41be38d62447e9681e66ec2eb170c3a2944`
- **Date (UTC):** 2026-08-15
- **Root manifest:** `provenance/r2a_grouping_contract_manifest.json`

## 1. What R2A delivers

R2A replaces the duplicated, non-deterministic grouping implementations in
`Meta_Ours` with a **single authoritative, locked grouping contract** plus a
**versioned, identity-bound NPZ cache**, and routes every training/validation and
prediction call site through it.

| Artifact | Purpose |
|---|---|
| `Meta_Ours/utils/canonical_grouping.py` | Single authoritative coordinate grouping + cache (contracts, exceptions, KMeans lock, shape-safe indicer, subbag builder, SHA-256 fingerprint, atomic versioned NPZ cache). |
| `Meta_Ours/datasets/canonical_bag.py` | Canonical bag loader boundary: H5 → validated raw `[N,D]`/`[N,2]` bag through the same contract. |
| `Meta_Ours/datasets/pre_input_data.py` | Thin compatibility adapter (delegates to canonical; noncanonical modes raise `UnsupportedGroupingModeError`). |
| `Meta_Ours/core_ours.py` | Train + val grouping call sites now use `canonical_group_wsi`; legacy `*.pkl` joblib cache never loaded (fails closed if present). |
| `Meta_Ours/run_ours.py` | Prediction grouping call site + new `--grouping_cache_dir` / `--grouping_cache_rebuild` args wired through `inner_args`. |
| `Meta_Ours/tests/test_canonical_grouping.py` | 56 synthetic CPU-only contract tests. |
| `provenance/r2a_grouping_contract_manifest.json` | R2A provenance manifest with hashes + test evidence. |

## 2. What was broken (baseline defects audited)

| # | Defect | Location |
|---|---|---|
| D1 | `/ICCV_GMMamba/` absolute-path `sys.path.append` hack | `datasets/pre_input_data.py:9` |
| D2 | Duplicated grouping implementations (pre_input_data + an older canonical_grouping, plus inline code in core/run/train scripts) | `datasets/pre_input_data.py`, `utils/canonical_grouping.py`, `core_ours.py`, `run_ours.py`, `train_candidate_e_fold.py` |
| D3 | `np.argwhere(labels==i).squeeze()` — shape-unsafe index construction (crashes for singleton groups) | both grouping files |
| D4 | Joblib `*.pkl` grouping caches keyed only by `'{data_dir}_{num_subbags}.pkl'` — unversioned, environment-bound, silently loaded | `core_ours.py:154-160`, `core_ours.py:341-347` |
| D5 | `random_grouping` calls undefined `split_array` → `NameError` at runtime | `datasets/pre_input_data.py:93` |
| D6 | `coords_grouping` used `coords.squeeze()`/`features.squeeze()` then KMeans on whatever dtype coords had | `datasets/pre_input_data.py:70-80` |

## 3. Locked canonical contract

```
G = 10, random_state = 0, n_init = "auto", algorithm = sklearn.cluster.KMeans
fit boundary:  KMeans(n_clusters=10, random_state=0, n_init="auto").fit(int64_coords)
indexing:      np.flatnonzero(labels == g) for g in 0..G-1  (stable order, no argwhere().squeeze())
partition:     every patch exactly once; empty groups rejected, never repaired
subbags:       every group is [1, N_g, D] float32, including N_g == 1
features:      float32 [N,D] or [1,N,D]; converted exactly once; N >= G enforced
coords:        integer (stored values); int64 at the sklearn boundary; width 2
fingerprint:   SHA-256 of the int64 labels assignment
```

KMeans-equivalence is asserted in tests against a reference
`KMeans(n_clusters=10, random_state=0, n_init="auto").fit(int64_coords)` call on
synthetic bags (multiple seeds and `N == G`).

## 4. Cache contract (deterministic reuse + fail-closed)

- Format: **NPZ, `allow_pickle=False`** — numeric arrays + UTF-8 JSON metadata as bytes (no joblib, no pickle).
- Identity binds **15 fields**: cache schema version, impl version, normalized slide id, SHA-256 of feature bytes, SHA-256 of coord bytes, feature/coord shape + dtype, `G`, `random_state`, `n_init`, algorithm, `numpy_version`, `sklearn_version`.
- Every load recomputes the full identity; a stale/corrupt entry is **never** silently used — it raises `CacheContractError` unless `rebuild=True`.
- Writes are **atomic** (tempfile + `fsync` + `os.replace`); no partial files left behind.
- Cache root is an explicit directory (`--grouping_cache_dir`); cache is **disabled** when the root is `None` (deterministic compute).
- Legacy `*.pkl` caches raise `LegacyPickleCacheError`; a stale legacy pkl at a call site fails closed rather than being loaded.

## 5. Adapter / scope boundary

`datasets/pre_input_data.grouping` is retained as a thin compatibility shim because
out-of-scope tools still import it (`utils/generate_heatmaps.py`,
`tests/verify_h5_shapes.py`, `train_candidate_e_fold.py`). `coords_grouping`
delegates to the canonical path (legacy argument order `(coords, features)` is
preserved); `embedding_grouping`, `random_grouping`, `seqential_grouping`,
`idx_grouping`, and `coords_grouping(c_norm=True)` raise
`UnsupportedGroupingModeError` — never a `NameError`.

## 6. Verification evidence

| Check | Result |
|---|---|
| R2A new tests (`tests/test_canonical_grouping.py`) | 56 PASS |
| Retained Meta_Ours tests (candidate_e_calibration, candidate_e_trainer_contract, grace_loss, smoke_test_hier) | 66 PASS |
| Combined Meta_Ours pytest | 122 PASS |
| `python -m py_compile` of all touched modules | OK |
| Static pattern bans (bare `.squeeze(`, `argwhere`, `joblib.load/dump`, `pickle.load/dump`, `/ICCV_GMMamba/`, `_{G}.pkl` path, `/dataset/`, `/home/`) | enforced by tests |

Known pre-existing baseline (not caused by R2A, out of scope, not fixed):
`Meta_Ours/tests/run_p0_verify.py` fails at baseline with
`ModuleNotFoundError: No module named 'tests.mock_gmmamba'` because `Meta_Ours/tests/`
is not a package.

## 7. Feature binding / checkpoint identity (unchanged, standing)

```
FEATURE BINDING: UNBOUND_R1_NO_FEATURE_ACCESS — training remains blocked
HISTORICAL CHECKPOINT-SOURCE IDENTITY: UNVERIFIED — standing R0 limitation
```

R2A touches no real feature bags, no splits, and no checkpoints. It only makes the
grouping/caching deterministic and fail-closed on synthetic inputs.

## 8. Reproduction commands

```bash
cd Meta_Ours
python -m pytest tests/test_canonical_grouping.py tests/test_candidate_e_calibration.py \
  tests/test_candidate_e_trainer_contract.py tests/test_grace_loss.py tests/smoke_test_hier.py -q
```

## 9. Stop condition

This step is **complete after a fresh clean-clone gate** of the parent
`repair/r2a-input-grouping-cache-20260815` branch (shallow clone, recursive
submodules, all gates + tests + clean worktrees). R2B/R2C and any scientific
experiment have **not** been started.
