"""
test_canonical_grouping.py — R2A contract tests.

Covers the single authoritative coordinate grouping + versioned NPZ cache:
  1. Input contract (raw/batched, dtypes, finite, N>=G, row match, feature dim).
  2. KMeans equivalence against a reference sklearn call on int64 coords.
  3. Subbag shapes: every group is [1,N_g,D] including singleton N_g=1.
  4. One-to-one patch partition; stable group order 0..G-1.
  5. Cache identity: fingerprint reuse, invalidation on feature/coord/G/seed/
     n_init/schema/dependency-version changes, corruption fail-closed.
  6. Atomic rebuild + legacy .pkl rejection + CWD independence.
  7. Static pattern bans in the canonical execution path.

Run:
    cd Meta_Ours && python -m pytest tests/test_canonical_grouping.py -q
"""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from utils.canonical_grouping import (  # noqa: E402
    ALGORITHM,
    CACHE_SCHEMA_VERSION,
    CANONICAL_FEATURE_DIM,
    CANONICAL_G,
    CANONICAL_KMEANS_ALGORITHM,
    CANONICAL_N_INIT,
    CANONICAL_RANDOM_STATE,
    GROUPING_IMPL_VERSION,
    REQUIRED_IDENTITY_FIELDS,
    REQUIRED_META_KEYS,
    _GroupingEngine,
    CacheContractError,
    GroupingCache,
    GroupingResult,
    InputContractError,
    LegacyPickleCacheError,
    UnsupportedGroupingModeError,
    canonical_group_wsi,
    validate_and_batch_input,
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_slide(n=500, d=CANONICAL_FEATURE_DIM, seed=0):
    rng = np.random.RandomState(seed)
    feat = rng.randn(n, d).astype(np.float32)
    coord = rng.randint(0, 100000, size=(n, 2)).astype(np.int64)
    return feat, coord


def reference_labels(coords_np, groups_num=CANONICAL_G):
    from sklearn.cluster import KMeans as ReferenceKMeans

    km = ReferenceKMeans(
        n_clusters=groups_num,
        random_state=CANONICAL_RANDOM_STATE,
        n_init=CANONICAL_N_INIT,
        algorithm=CANONICAL_KMEANS_ALGORITHM,
    )
    return km.fit(coords_np).labels_.astype(np.int64)


def total_patches(subbags):
    return sum(int(s.shape[1]) for s in subbags)


# ---------------------------------------------------------------------------
# Canonical bag loader boundary (datasets/canonical_bag.py)
# ---------------------------------------------------------------------------


@pytest.fixture()
def h5_bag(tmp_path):
    import h5py

    feat, coord = make_slide(n=300, seed=13)
    path = tmp_path / "slideA.h5"
    with h5py.File(path, "w") as hf:
        hf.create_dataset("features", data=feat)
        hf.create_dataset("coords", data=coord)
    return str(path), feat, coord


class TestCanonicalBagLoader:
    def test_load_roundtrip(self, h5_bag):
        from datasets.canonical_bag import load_canonical_bag

        path, feat, coord = h5_bag
        bag = load_canonical_bag(path, slide_id="slideA")
        assert bag.slide_id == "slideA"
        assert bag.N == 300 and bag.feature_dim == CANONICAL_FEATURE_DIM
        assert bag.features.dtype == np.float32
        assert bag.coords.dtype == np.int64
        assert np.array_equal(bag.features, feat)
        assert np.array_equal(bag.coords, coord)

    def test_load_batched_matches_direct(self, h5_bag):
        from datasets.canonical_bag import load_canonical_bag

        path, feat, coord = h5_bag
        bag = load_canonical_bag(path, slide_id="slideA")
        fb, cb, cn = bag.to_batched()
        assert fb.shape == (1, 300, CANONICAL_FEATURE_DIM)
        assert cb.shape == (1, 300, 2) and cb.dtype == torch.int64
        assert cn.shape == (300, 2) and cn.dtype == np.int64

    def test_missing_key_rejected(self, tmp_path):
        import h5py

        from datasets.canonical_bag import H5BagLoadError, load_canonical_bag

        path = tmp_path / "bad.h5"
        with h5py.File(path, "w") as hf:
            hf.create_dataset("features", data=np.zeros((5, 8), np.float32))
        with pytest.raises(H5BagLoadError):
            load_canonical_bag(path)

    def test_wrong_feature_dim_rejected_when_pinned(self, h5_bag):
        from datasets.canonical_bag import load_canonical_bag

        path, _, _ = h5_bag
        with pytest.raises(InputContractError):
            load_canonical_bag(path, expected_feature_dim=512)

    def test_missing_file_rejected(self, tmp_path):
        from datasets.canonical_bag import H5BagLoadError, load_canonical_bag

        with pytest.raises(H5BagLoadError):
            load_canonical_bag(str(tmp_path / "nope.h5"))

    def test_default_slide_id_is_stem(self, h5_bag):
        from datasets.canonical_bag import load_canonical_bag

        path, _, _ = h5_bag
        assert load_canonical_bag(path).slide_id == "slideA"


# ---------------------------------------------------------------------------
# 1. Input contract
# ---------------------------------------------------------------------------


class TestInputContract:
    def test_raw_numpy_accepted(self):
        feat, coord = make_slide()
        res = canonical_group_wsi(feat, coord)
        res.validate(CANONICAL_G)
        assert total_patches(res.subbags) == feat.shape[0]

    def test_batched_and_raw_are_identical(self):
        feat, coord = make_slide()
        raw = canonical_group_wsi(feat, coord)
        batched = canonical_group_wsi(feat[None], coord[None])
        assert all(torch.equal(a, b) for a, b in zip(raw.subbags, batched.subbags))

    def test_features_float32_converted_exactly_once(self):
        feat, coord = make_slide()
        res = canonical_group_wsi(feat.astype(np.float64), coord)
        assert all(s.dtype == torch.float32 for s in res.subbags)

    def test_coords_must_be_integer(self):
        feat, coord = make_slide()
        with pytest.raises(InputContractError):
            canonical_group_wsi(feat, coord.astype(np.float64))

    def test_non_finite_features_rejected(self):
        feat, coord = make_slide()
        feat[3, 5] = np.nan
        with pytest.raises(InputContractError):
            canonical_group_wsi(feat, coord)

    def test_row_mismatch_rejected(self):
        feat, coord = make_slide()
        with pytest.raises(InputContractError):
            canonical_group_wsi(feat, coord[:200])

    def test_n_below_g_rejected(self):
        feat, coord = make_slide()
        with pytest.raises(InputContractError):
            canonical_group_wsi(feat[:5], coord[:5])

    def test_n_equal_g_allows_ten_singleton_subbags(self):
        feat, coord = make_slide(n=10)
        res = canonical_group_wsi(feat, coord)
        res.validate(CANONICAL_G)
        assert len(res.subbags) == CANONICAL_G
        assert all(s.shape == (1, 1, CANONICAL_FEATURE_DIM) for s in res.subbags)
        assert total_patches(res.subbags) == 10

    def test_wrong_feature_dim_rejected_by_default(self):
        feat, coord = make_slide(d=512)
        with pytest.raises(InputContractError):
            canonical_group_wsi(feat, coord)

    def test_explicit_expected_feature_dim_accepted_noncanonical(self):
        # Non-1536 grouping is allowed only via the explicitly named internal
        # _GroupingEngine (test/noncanonical path); the frozen canonical route
        # canonical_group_wsi rejects it.
        feat, coord = make_slide(d=512)
        engine = _GroupingEngine(groups_num=CANONICAL_G, expected_feature_dim=512)
        res = engine.group_wsi(feat, coord)
        assert all(s.shape[2] == 512 for s in res.subbags)


# ---------------------------------------------------------------------------
# 2. KMeans equivalence against reference
# ---------------------------------------------------------------------------


class TestKMeansEquivalence:
    @pytest.mark.parametrize("seed", [0, 1, 7, 42])
    def test_labels_match_reference(self, seed):
        feat, coord = make_slide(seed=seed)
        res = canonical_group_wsi(feat, coord)
        _, _, coords_np = validate_and_batch_input(feat, coord)
        assert np.array_equal(res.labels, reference_labels(coords_np))

    def test_labels_match_reference_n_equal_g(self):
        feat, coord = make_slide(n=10, seed=3)
        res = canonical_group_wsi(feat, coord)
        _, _, coords_np = validate_and_batch_input(feat, coord)
        assert np.array_equal(res.labels, reference_labels(coords_np))

    def test_labels_match_reference_batched(self):
        feat, coord = make_slide(seed=11)
        res = canonical_group_wsi(feat[None], coord[None])
        _, _, coords_np = validate_and_batch_input(feat, coord)
        assert np.array_equal(res.labels, reference_labels(coords_np))


# ---------------------------------------------------------------------------
# 3 + 4. Subbag shapes, partition, group order
# ---------------------------------------------------------------------------


class TestPartition:
    @pytest.mark.parametrize("n", [100, 500, 1000])
    def test_partition_is_one_to_one(self, n):
        feat, coord = make_slide(n=n, seed=9)
        res = canonical_group_wsi(feat, coord)
        res.validate(CANONICAL_G)
        assert total_patches(res.subbags) == n
        concat = np.concatenate(res.ordered_indices)
        assert np.unique(concat).shape[0] == n

    def test_group_order_is_zero_to_g_minus_one(self):
        feat, coord = make_slide(n=300, seed=5)
        res = canonical_group_wsi(feat, coord)
        for g in range(CANONICAL_G):
            assert int(res.labels[res.ordered_indices[g]].min()) == g
            assert int(res.labels[res.ordered_indices[g]].max()) == g

    def test_fingerprint_is_sha256_hex(self):
        feat, coord = make_slide(n=200, seed=2)
        res = canonical_group_wsi(feat, coord)
        assert re.fullmatch(r"[0-9a-f]{64}", res.fingerprint)

    def test_fingerprint_reproducible(self):
        feat, coord = make_slide(n=200, seed=2)
        a = canonical_group_wsi(feat, coord)
        b = canonical_group_wsi(feat.copy(), coord.copy())
        assert a.fingerprint == b.fingerprint


# ---------------------------------------------------------------------------
# 5. Cache identity and fail-closed behavior
# ---------------------------------------------------------------------------


class TestCache:
    def _write_cache(self, tmpdir, feat, coord, slide="s1", **identity_kw):
        c = GroupingCache(cache_root=str(tmpdir))
        fb, cb, _ = validate_and_batch_input(feat, coord)
        res = canonical_group_wsi(feat, coord, slide_id=slide)
        c.write(
            slide, fb, cb, res, CANONICAL_G, CANONICAL_RANDOM_STATE,
            CANONICAL_N_INIT, **identity_kw,
        )
        return c

    def test_cache_reuse_matches_compute(self, tmp_path):
        feat, coord = make_slide(n=400, seed=0)
        root = str(tmp_path)
        a = canonical_group_wsi(feat, coord, slide_id="s", cache_root=root)
        b = canonical_group_wsi(feat, coord, slide_id="s", cache_root=root)
        assert a.fingerprint == b.fingerprint
        assert all(torch.equal(x, y) for x, y in zip(a.subbags, b.subbags))
        assert (tmp_path / "s.npz").is_file()

    def test_feature_mutation_invalidates(self, tmp_path):
        feat, coord = make_slide(n=300, seed=1)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        bad = fb.clone()
        bad[0, 0, 0] += 1.0
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", bad, cb, CANONICAL_G, CANONICAL_RANDOM_STATE,
                CANONICAL_N_INIT,
            )

    def test_coord_mutation_invalidates(self, tmp_path):
        feat, coord = make_slide(n=300, seed=1)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        bad_c = cb.clone()
        bad_c[0, 0, 0] += 1
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, bad_c, CANONICAL_G, CANONICAL_RANDOM_STATE,
                CANONICAL_N_INIT,
            )

    def test_groups_num_change_invalidates(self, tmp_path):
        feat, coord = make_slide(n=400, seed=1)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, cb, 12, CANONICAL_RANDOM_STATE, CANONICAL_N_INIT,
            )

    def test_random_state_change_invalidates(self, tmp_path):
        feat, coord = make_slide(n=400, seed=1)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, cb, CANONICAL_G, 1, CANONICAL_N_INIT,
            )

    def test_n_init_change_invalidates(self, tmp_path):
        feat, coord = make_slide(n=400, seed=1)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, cb, CANONICAL_G, CANONICAL_RANDOM_STATE, "auto_changed",
            )

    def test_schema_version_change_invalidates(self, tmp_path):
        feat, coord = make_slide(n=400, seed=1)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, cb, CANONICAL_G, CANONICAL_RANDOM_STATE,
                CANONICAL_N_INIT, cache_schema_version="r2a-cache-v1",
            )

    def test_impl_version_change_invalidates(self, tmp_path):
        feat, coord = make_slide(n=400, seed=1)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, cb, CANONICAL_G, CANONICAL_RANDOM_STATE,
                CANONICAL_N_INIT, grouping_impl_version="r2a-canonical-v2",
            )

    def test_numpy_version_change_invalidates(self, tmp_path):
        feat, coord = make_slide(n=400, seed=1)
        self._write_cache(
            tmp_path, feat, coord, numpy_version="1.26.4", sklearn_version="1.5.0"
        )
        fb, cb, _ = validate_and_batch_input(feat, coord)
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, cb, CANONICAL_G, CANONICAL_RANDOM_STATE,
                CANONICAL_N_INIT, numpy_version="2.1.3", sklearn_version="1.6.1",
            )

    def test_corrupt_cache_fails_closed(self, tmp_path):
        feat, coord = make_slide(n=300, seed=4)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        path = tmp_path / "s1.npz"
        with open(path, "wb") as fh:
            fh.write(b"garbage-not-npz")
        with pytest.raises(CacheContractError):
            GroupingCache(str(tmp_path)).load(
                "s1", fb, cb, CANONICAL_G, CANONICAL_RANDOM_STATE,
                CANONICAL_N_INIT,
            )

    def test_rebuild_recovers_from_stale(self, tmp_path):
        feat, coord = make_slide(n=300, seed=4)
        self._write_cache(tmp_path, feat, coord)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        bad = fb.clone()
        bad[0, 0, 0] += 1.0
        res = canonical_group_wsi(
            bad, cb[0], slide_id="s1", cache_root=str(tmp_path), rebuild=True
        )
        assert (tmp_path / "s1.npz").is_file()
        ok = GroupingCache(str(tmp_path)).load(
            "s1", bad, cb, CANONICAL_G, CANONICAL_RANDOM_STATE, CANONICAL_N_INIT,
        )
        assert ok.fingerprint == res.fingerprint

    def test_atomic_write_leaves_no_temp_files(self, tmp_path):
        feat, coord = make_slide(n=200, seed=6)
        self._write_cache(tmp_path, feat, coord)
        leftovers = [p for p in os.listdir(str(tmp_path)) if p.endswith(".tmp.npz")]
        assert leftovers == []

    def test_cache_disabled_when_root_none(self):
        feat, coord = make_slide(n=200, seed=8)
        res = canonical_group_wsi(feat, coord, cache_root=None)
        assert len(res.subbags) == CANONICAL_G


# ---------------------------------------------------------------------------
# 6. Legacy .pkl rejection + CWD independence
# ---------------------------------------------------------------------------


class TestLegacyRejectionAndCwd:
    def test_legacy_pkl_path_rejected(self, tmp_path):
        from utils.canonical_grouping import reject_legacy_pkl

        with pytest.raises(LegacyPickleCacheError):
            reject_legacy_pkl(tmp_path / "slide_10.pkl")
        # .npz paths are not legacy pickles
        reject_legacy_pkl(tmp_path / "slide_10.npz")

    def test_pkl_cache_root_rejected(self, tmp_path):
        p = str(tmp_path / "x.pkl")
        with pytest.raises(LegacyPickleCacheError):
            GroupingCache(cache_root=p)

    def test_pickle_ext_cache_root_rejected(self, tmp_path):
        p = str(tmp_path / "x.pickle")
        with pytest.raises(LegacyPickleCacheError):
            GroupingCache(cache_root=p)

    def test_cache_rooted_absolutely_is_cwd_independent(self, tmp_path):
        # A cache written from a different CWD must be found at the same root.
        feat, coord = make_slide(n=250, seed=3)
        root = tmp_path / "cache"
        root.mkdir()
        with tempfile.TemporaryDirectory() as other_cwd:
            old = os.getcwd()
            try:
                os.chdir(other_cwd)
                canonical_group_wsi(
                    feat, coord, slide_id="slideA", cache_root=str(root)
                )
            finally:
                os.chdir(old)
        assert (root / "slideA.npz").is_file()
        res = canonical_group_wsi(
            feat, coord, slide_id="slideA", cache_root=str(root)
        )
        assert len(res.subbags) == CANONICAL_G

    def test_legacy_pkl_on_disk_is_not_loaded_by_helpers(self, tmp_path):
        # Datasets/pre_input_data adapter never builds *_G.pkl paths.
        from datasets import pre_input_data

        assert not any(
            line.strip().startswith("import joblib")
            for line in open(pre_input_data.__file__).readlines()
        )


# ---------------------------------------------------------------------------
# 7. Adapter delegations (pre_input_data) + static bans
# ---------------------------------------------------------------------------


class TestAdapter:
    def test_coords_grouping_delegates_to_canonical(self):
        from datasets.pre_input_data import grouping as legacy_grouping

        feat, coord = make_slide(n=300, seed=0)
        adapter = legacy_grouping(CANONICAL_G)
        feat_groups = adapter.coords_grouping(coord, feat)
        reference = canonical_group_wsi(feat, coord)
        assert len(feat_groups) == CANONICAL_G
        assert all(
            torch.equal(a, b)
            for a, b in zip(feat_groups, reference.subbags)
        )

    def test_noncanonical_modes_raise_unsupported(self):
        from datasets.pre_input_data import grouping as legacy_grouping

        feat, coord = make_slide(n=200, seed=0)
        g = legacy_grouping(CANONICAL_G)
        with pytest.raises(UnsupportedGroupingModeError):
            g.embedding_grouping(feat)
        with pytest.raises(UnsupportedGroupingModeError):
            g.random_grouping(feat)
        with pytest.raises(UnsupportedGroupingModeError):
            g.seqential_grouping(feat)
        with pytest.raises(UnsupportedGroupingModeError):
            g.idx_grouping(torch.zeros(200, dtype=torch.int64), feat)
        with pytest.raises(UnsupportedGroupingModeError):
            g.coords_grouping(coord, feat, c_norm=True)


class TestStaticBans:
    """Banned patterns in the canonical execution path source files.

    Only executable code is inspected (docstrings and comments are stripped) so
    that documentation of the ban itself never trips the check.
    """

    CANONICAL_FILES = [
        "utils/canonical_grouping.py",
        "datasets/canonical_bag.py",
    ]
    CALL_SITE_FILES = [
        "core_ours.py",
        "run_ours.py",
    ]

    @staticmethod
    def _code_only(rel: str) -> str:
        """Return source with docstrings and comments removed."""
        import tokenize
        import io

        path = str(REPO_ROOT / rel)
        tokens = tokenize.generate_tokens(io.open(path, encoding="utf-8").readline)
        out = []
        for tok in tokens:
            if tok.type in (tokenize.STRING, tokenize.COMMENT,
                            tokenize.NL, tokenize.NEWLINE,
                            tokenize.INDENT, tokenize.DEDENT,
                            tokenize.ENCODING):
                continue
            out.append(tok.string)
        return "".join(out)

    def _source(self, rel):
        return (REPO_ROOT / rel).read_text()

    def test_no_bare_squeeze_in_canonical_modules(self):
        for rel in self.CANONICAL_FILES:
            code = self._code_only(rel)
            # banned: bare `.squeeze(` (unsqueeze(0) is fine, it's `.unsqueeze(`)
            assert not re.search(r"\.squeeze\(", code), (
                f"{rel} contains a bare .squeeze( call"
            )

    def test_no_argwhere_in_canonical_modules(self):
        for rel in self.CANONICAL_FILES:
            assert "argwhere" not in self._code_only(rel), rel

    def test_no_joblib_or_pickle_load_dump_in_canonical_modules(self):
        for rel in self.CANONICAL_FILES:
            code = self._code_only(rel)
            assert "joblib.load" not in code and "joblib.dump" not in code, rel
            assert "pickle.load" not in code and "pickle.dump" not in code, rel

    def test_no_legacy_pkl_path_pattern_in_canonical_modules(self):
        for rel in self.CANONICAL_FILES:
            assert "_{CANONICAL_G}.pkl" not in self._code_only(rel), rel

    def test_no_iccv_absolute_path_hack_in_adapter(self):
        src = self._source("datasets/pre_input_data.py")
        assert "sys.path.append" not in src

    def test_call_sites_no_longer_use_legacy_grouping(self):
        for rel in self.CALL_SITE_FILES:
            src = self._source(rel)
            assert "from datasets.pre_input_data import grouping" not in src, rel
            assert "coords_grouping(" not in src, rel
            assert "joblib.load" not in src and "joblib.dump" not in src, rel

    def test_call_sites_route_through_canonical_group_wsi(self):
        for rel in self.CALL_SITE_FILES:
            assert "canonical_group_wsi(" in self._source(rel), rel

    def test_no_absolute_data_paths_in_canonical_modules(self):
        for rel in self.CANONICAL_FILES:
            assert "/dataset/" not in self._source(rel), rel
            assert "/ICCV_GMMamba/" not in self._source(rel), rel
            assert "/home/" not in self._source(rel), rel

    def test_call_sites_use_frozen_constants(self):
        for rel in self.CALL_SITE_FILES:
            src = self._source(rel)
            assert "groups_num=args.num_subbags" not in src, rel
            assert "groups_num=inner_args.num_subbags" not in src, rel
            assert "expected_feature_dim=feature_dim" not in src, rel
            assert "CANONICAL_KMEANS_ALGORITHM" in src, rel
            assert "CANONICAL_RANDOM_STATE" in src, rel
            assert "CANONICAL_N_INIT" in src, rel


# ---------------------------------------------------------------------------
# 8. Frozen canonical lock (R2A.1)
# ---------------------------------------------------------------------------


class TestFrozenCanonicalLock:
    """The canonical route rejects any non-frozen parameter."""

    @pytest.mark.parametrize("kwargs", [
        {"groups_num": 12},
        {"random_state": 1},
        {"n_init": "k-means++"},
        {"algorithm": "elkan"},
        {"expected_feature_dim": 512},
    ])
    def test_canonical_route_rejects_altered_params(self, kwargs):
        feat, coord = make_slide()
        with pytest.raises(InputContractError):
            canonical_group_wsi(feat, coord, **kwargs)


# ---------------------------------------------------------------------------
# 9. Low-level engine isolation (R2A.1)
# ---------------------------------------------------------------------------


class TestLowLevelEngineIsolation:
    """The internal _GroupingEngine is configurable; it validates N >= its own G."""

    def test_engine_uses_its_own_g_not_constant_10(self):
        feat, coord = make_slide(n=11, seed=0)
        engine = _GroupingEngine(groups_num=12)
        with pytest.raises(InputContractError):
            engine.group_wsi(feat, coord)  # N=11 < G=12 (would pass under constant-10)

    def test_engine_accepts_n_equal_own_g(self):
        feat, coord = make_slide(n=12, seed=1)
        engine = _GroupingEngine(groups_num=12)
        res = engine.group_wsi(feat, coord)
        res.validate(12)
        assert len(res.subbags) == 12
        assert total_patches(res.subbags) == 12

    def test_engine_below_g_rejected_at_boundary(self):
        feat, coord = make_slide(n=9, seed=2)
        engine = _GroupingEngine(groups_num=10)
        with pytest.raises(InputContractError):
            engine.group_wsi(feat, coord)


# ---------------------------------------------------------------------------
# 10. Identity field list single source of truth (R2A.1)
# ---------------------------------------------------------------------------


class TestIdentityFieldListSingleSource:
    """The identity field list is defined in one place; its count is programmatic."""

    def test_identity_field_count_is_16(self):
        assert len(REQUIRED_IDENTITY_FIELDS) == 16
        assert REQUIRED_META_KEYS == REQUIRED_IDENTITY_FIELDS + ("payload_sha256",)

    def test_written_meta_keys_match_required(self, tmp_path):
        feat, coord = make_slide(n=200, seed=0)
        root = str(tmp_path)
        canonical_group_wsi(feat, coord, slide_id="s", cache_root=root)
        with np.load(tmp_path / "s.npz", allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_bytes"]).decode("utf-8"))
        assert set(meta.keys()) == set(REQUIRED_META_KEYS)
        assert all(f in meta for f in REQUIRED_IDENTITY_FIELDS)
        assert meta["algorithm"] == CANONICAL_KMEANS_ALGORITHM


# ---------------------------------------------------------------------------
# 11. Adversarial cache matrix (R2A.1)
# ---------------------------------------------------------------------------


class TestAdversarialCache:
    """R2A.1 adversarial NPZ cache matrix (synthetic, allow_pickle=False)."""

    def _make_valid_cache(self, tmp_path, n=300, seed=4):
        feat, coord = make_slide(n=n, seed=seed)
        root = str(tmp_path)
        canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)
        return feat, coord, root

    def _arrays(self, root):
        with np.load(Path(root) / "adv.npz", allow_pickle=False) as z:
            return {
                "labels": np.asarray(z["labels"]),
                "order_offsets": np.asarray(z["order_offsets"]),
                "order_indices": np.asarray(z["order_indices"]),
                "meta_bytes": np.asarray(z["meta_bytes"]),
            }

    def test_extra_member_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        extra = np.asarray(arrays["order_offsets"])
        np.savez_compressed(Path(root) / "adv.npz", **arrays, extra_member=extra)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_missing_member_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        del arrays["order_indices"]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_object_member_rejected_before_deserialization(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["labels"] = np.array([1, 2, 3], dtype=object)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_meta_bytes_wrong_dtype_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["meta_bytes"] = np.array([1, 2, 3], dtype=np.int64)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_meta_bytes_wrong_rank_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["meta_bytes"] = np.zeros((2, 4), dtype=np.uint8)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_malformed_utf8_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["meta_bytes"] = np.frombuffer(b"\xff\xfe\x00\x01", dtype=np.uint8)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_non_object_json_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["meta_bytes"] = np.frombuffer(b"[1, 2, 3]", dtype=np.uint8)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_missing_meta_key_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        meta = json.loads(bytes(arrays["meta_bytes"]).decode("utf-8"))
        del meta["algorithm"]
        arrays["meta_bytes"] = np.frombuffer(
            json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8
        )
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_extra_meta_key_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        meta = json.loads(bytes(arrays["meta_bytes"]).decode("utf-8"))
        meta["bogus"] = 1
        arrays["meta_bytes"] = np.frombuffer(
            json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8
        )
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_labels_wrong_dtype_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["labels"] = arrays["labels"].astype(np.int32)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_labels_wrong_rank_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["labels"] = arrays["labels"][:, None]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_labels_wrong_length_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["labels"] = arrays["labels"][:-1]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_labels_out_of_range_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["labels"][0] = CANONICAL_G
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_labels_missing_group_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["labels"] = (arrays["labels"] % (CANONICAL_G - 1)).astype(np.int64)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_offsets_wrong_dtype_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_offsets"] = arrays["order_offsets"].astype(np.int32)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_offsets_wrong_rank_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_offsets"] = arrays["order_offsets"][:, None]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_offsets_wrong_length_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_offsets"] = arrays["order_offsets"][:-1]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_offsets_wrong_start_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_offsets"][0] = 1
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_offsets_wrong_end_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_offsets"][-1] = len(arrays["labels"]) + 1
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_offsets_not_strictly_increasing_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_offsets"][1] = arrays["order_offsets"][0]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_indices_wrong_dtype_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_indices"] = arrays["order_indices"].astype(np.int32)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_indices_wrong_rank_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_indices"] = arrays["order_indices"][:, None]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_indices_wrong_length_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_indices"] = arrays["order_indices"][:-1]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_indices_out_of_range_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_indices"][0] = len(arrays["labels"])
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_indices_duplicate_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        arrays["order_indices"][0] = arrays["order_indices"][1]
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_labels_indices_inconsistent_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        off = arrays["order_offsets"].copy()
        idx = arrays["order_indices"].copy()
        lo0, hi0 = int(off[0]), int(off[1])
        lo1, hi1 = int(off[1]), int(off[2])
        # Swap a single index between segment 0 and 1 (maintains permutation,
        # but segment 0 no longer equals flatnonzero(labels==0))
        new_idx = idx.copy()
        new_idx[lo0], new_idx[lo1] = new_idx[lo1], new_idx[lo0]
        arrays["order_indices"] = new_idx
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_groups_swapped_labels_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        labels = arrays["labels"].copy()
        l0 = labels == 0
        l1 = labels == 1
        labels[l0] = 1
        labels[l1] = 0
        arrays["labels"] = labels
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_payload_sha_mismatch_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        meta = json.loads(bytes(arrays["meta_bytes"]).decode("utf-8"))
        meta["payload_sha256"] = "0" * 64
        arrays["meta_bytes"] = np.frombuffer(
            json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8
        )
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_consistent_relabel_payload_caught(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        arrays = self._arrays(root)
        labels = arrays["labels"].copy()
        G = CANONICAL_G
        new_labels = ((labels + 1) % G).astype(np.int64)
        indices = [np.flatnonzero(new_labels == g) for g in range(G)]
        off = np.concatenate(([0], np.cumsum([len(i) for i in indices]))).astype(np.int64)
        arrays["labels"] = new_labels
        arrays["order_offsets"] = off
        arrays["order_indices"] = np.concatenate(indices).astype(np.int64)
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)

    def test_algorithm_identity_mismatch_rejected(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        fb, cb, _ = validate_and_batch_input(feat, coord)
        with pytest.raises(CacheContractError):
            GroupingCache(root).load(
                "adv", fb, cb, CANONICAL_G, CANONICAL_RANDOM_STATE,
                CANONICAL_N_INIT, algorithm="elkan",
            )

    def test_stale_corrupt_fail_default_rebuild_recovers(self, tmp_path):
        feat, coord, root = self._make_valid_cache(tmp_path)
        # corrupt: swap labels 0 and 1 (valid partition but inconsistent with indices)
        arrays = self._arrays(root)
        labels = arrays["labels"].copy()
        l0 = labels == 0
        l1 = labels == 1
        labels[l0] = 1
        labels[l1] = 0
        arrays["labels"] = labels
        np.savez_compressed(Path(root) / "adv.npz", **arrays)
        with pytest.raises(CacheContractError):
            canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)
        # rebuild recovers
        res = canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root, rebuild=True)
        assert len(res.subbags) == CANONICAL_G
        ok = canonical_group_wsi(feat, coord, slide_id="adv", cache_root=root)
        assert ok.fingerprint == res.fingerprint

    def test_n_equal_g_singleton_roundtrip(self, tmp_path):
        feat, coord = make_slide(n=CANONICAL_G, seed=3)
        root = str(tmp_path)
        a = canonical_group_wsi(feat, coord, slide_id="s10", cache_root=root)
        assert all(s.shape == (1, 1, CANONICAL_FEATURE_DIM) for s in a.subbags)
        b = canonical_group_wsi(feat, coord, slide_id="s10", cache_root=root)
        assert a.fingerprint == b.fingerprint
        assert np.array_equal(a.labels, b.labels)
        assert all(np.array_equal(x, y) for x, y in zip(a.ordered_indices, b.ordered_indices))
        assert all(torch.equal(x, y) for x, y in zip(a.subbags, b.subbags))