"""
canonical_grouping.py — Single authoritative, deterministic coordinate grouping.

R2A: replaces the duplicated/legacy grouping implementations found in
datasets/pre_input_data.py and the older utils/canonical_grouping.py. Every
canonical training, validation, and future-prediction grouping call MUST route
through this module.

R2A.1 closeout (post-R2A independent audit): this module is the strict
enforcement point for the frozen canonical contract. All non-default values are
rejected at the canonical entry point (canonical_group_wsi); the only
configurable grouping primitive is the internal _GroupingEngine, which is
named/isolated as noncanonical and is unreachable from the canonical route
without an explicit opt-out that production never sets.

Contracts enforced here:
  1. Canonical bag contract (one slide per batch; features float32 [1,N,D];
     coords original dtype must be EXACTLY signed int64 [1,N,2]; finite
     values; N >= G (validated with the grouping instance's own G, never the
     constant 10); row counts match; no silent min(G, N), no row
     dropping/duplication, no feature-dim flattening, no int8/16/32/unsigned/
     float/bool/object coordinate coercion).
  2. Locked KMeans semantics: KMeans(n_clusters=10, random_state=0,
     n_init="auto", algorithm="lloyd").fit(int64_coords_numpy). The algorithm
     parameter is passed explicitly to sklearn.
  3. Shape-safe index construction via np.flatnonzero; stable group order
     0..G-1; every patch index exactly once across groups; empty groups and
     invariant violations are rejected, never repaired.
  4. Every subbag is [1, N_g, D] with N_g > 0; never a collapsed view.
  5. SHA-256 assignment fingerprint (MD5 is never used for integrity here).
  6. Versioned, data-only grouping cache (NPZ, allow_pickle=False) whose
     identity binds feature bytes, coordinate bytes, grouping configuration
     (including the pinned algorithm), and dependency versions, plus a
     deterministic payload SHA-256 over canonical serialized labels, offsets,
     and ordered indices verified before reuse. The NPZ member set must be
     exactly {labels, order_offsets, order_indices, meta_bytes}; missing or
     extra members, object arrays, wrong dtypes/ranks, malformed metadata,
     per-group segment != np.flatnonzero(labels == g), and empty groups are
     rejected. Legacy *.pkl caches are rejected, never loaded.

This module contains NO bare `.squeeze()` calls, NO np.argwhere(...).squeeze(),
NO joblib/pickle, and NO absolute-path hacks.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from sklearn.cluster import KMeans

# ---------------------------------------------------------------------------
# Locked canonical parameters / schema versions
# ---------------------------------------------------------------------------
CANONICAL_G = 10
CANONICAL_RANDOM_STATE = 0
CANONICAL_N_INIT = "auto"
CANONICAL_KMEANS_ALGORITHM = "lloyd"
CANONICAL_FEATURE_DIM = 1536
COORD_WIDTH = 2

# Bumped in R2A.1: strict NPZ member/dtype/rank/segment validation plus the
# deterministic payload SHA-256 verified before reuse.
CACHE_SCHEMA_VERSION = "r2a-cache-v2"
GROUPING_IMPL_VERSION = "r2a1-canonical-coord-kmeans-v1"
ALGORITHM = "sklearn.cluster.KMeans"

# Single source of truth for the cache identity field list. Code, tests, and
# generated provenance/report validation must use len(REQUIRED_IDENTITY_FIELDS)
# — never a manually claimed count.
REQUIRED_IDENTITY_FIELDS = (
    "cache_schema_version", "grouping_impl_version", "normalized_slide_id",
    "feature_sha256", "coord_sha256", "feature_shape", "feature_dtype",
    "coord_shape", "coord_dtype", "groups_num", "random_state", "n_init",
    "algorithm", "n_init_resolved_note", "numpy_version", "sklearn_version",
)

# Exact meta keys stored in the NPZ: the identity fields plus the payload hash.
REQUIRED_META_KEYS = REQUIRED_IDENTITY_FIELDS + ("payload_sha256",)

# Exact NPZ member set.
_REQUIRED_MEMBER_SET = frozenset({"labels", "order_offsets", "order_indices",
                                  "meta_bytes"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class CanonicalGroupingError(Exception):
    """Base class for all canonical grouping / input / cache errors."""


class InputContractError(CanonicalGroupingError):
    """The canonical bag contract was violated (shape/dtype/finite/count)."""


class GroupingContractError(CanonicalGroupingError):
    """KMeans labels or index partition violated the grouping contract."""


class CacheContractError(CanonicalGroupingError):
    """Cache identity mismatch, corruption, or unsafe content."""


class LegacyPickleCacheError(CacheContractError):
    """A legacy joblib/pickle grouping cache was explicitly requested."""


class UnsupportedGroupingModeError(CanonicalGroupingError):
    """A noncanonical grouping mode was requested (retired in R2A)."""


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class GroupingResult:
    labels: np.ndarray                 # int64 [N]
    ordered_indices: list[np.ndarray]  # G arrays, each int64 [N_g]
    subbags: list[torch.Tensor]        # G tensors, each [1, N_g, D] float32
    fingerprint: str                   # SHA-256 hex of the assignment

    def validate(self, groups_num: int) -> None:
        """Enforce full label/index/subbag consistency, not just lengths."""
        if self.labels.ndim != 1:
            raise GroupingContractError(
                f"labels must be 1-D, got {self.labels.ndim}D"
            )
        if self.labels.dtype != np.int64:
            raise GroupingContractError(
                f"labels must be int64, got {self.labels.dtype}"
            )
        N = int(self.labels.shape[0])
        if N == 0:
            raise GroupingContractError("empty labels (N=0) are not groupable")
        if int(self.labels.min()) < 0 or int(self.labels.max()) >= groups_num:
            raise GroupingContractError(
                f"labels outside [0, {groups_num-1}]"
            )
        present = set(np.unique(self.labels).tolist())
        if len(present) != groups_num:
            raise GroupingContractError(
                f"labels do not cover every group ID: got {sorted(present)}"
            )
        if len(self.ordered_indices) != groups_num:
            raise GroupingContractError(
                f"expected {groups_num} index arrays, got "
                f"{len(self.ordered_indices)}"
            )
        concat = np.concatenate(self.ordered_indices)
        if concat.shape[0] != N:
            raise GroupingContractError(
                f"indices cover {concat.shape[0]} patches, expected {N}"
            )
        if np.unique(concat).shape[0] != N:
            raise GroupingContractError("indices are not a one-to-one partition")
        for i, idx in enumerate(self.ordered_indices):
            if idx.ndim != 1 or idx.dtype != np.int64:
                raise GroupingContractError(
                    f"group {i} indices must be int64 1-D, got "
                    f"{idx.ndim}D {idx.dtype}"
                )
            if idx.shape[0] == 0:
                raise GroupingContractError(
                    f"group {i} is empty; empty groups are rejected, not repaired"
                )
            expected = np.flatnonzero(self.labels == i)
            if not np.array_equal(idx, expected):
                raise GroupingContractError(
                    f"group {i} index segment != flatnonzero(labels=={i})"
                )
        if len(self.subbags) != groups_num:
            raise GroupingContractError(
                f"expected {groups_num} subbags, got {len(self.subbags)}"
            )
        for i, s in enumerate(self.subbags):
            if s.dim() != 3 or s.shape[0] != 1:
                raise GroupingContractError(
                    f"subbag {i} must be [1,N_g,D], got {tuple(s.shape)}"
                )
            if s.shape[1] != self.ordered_indices[i].shape[0]:
                raise GroupingContractError(
                    f"subbag {i} N_g {s.shape[1]} != index segment length "
                    f"{self.ordered_indices[i].shape[0]}"
                )
            if s.shape[1] == 0:
                raise GroupingContractError(
                    f"subbag {i} is empty; empty groups are rejected"
                )


# ---------------------------------------------------------------------------
# Input contract: validate + batch exactly once
# ---------------------------------------------------------------------------
def _to_torch(x: Any, name: str, *, on_cpu: bool) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.detach()
    else:
        arr = np.asarray(x)
        if arr.dtype == object:
            raise InputContractError(f"{name}: object array is not a numeric bag")
        t = torch.from_numpy(arr)
    return t.cpu() if on_cpu else t


def validate_and_batch_input(
    features: Any,
    coords: Any,
    expected_feature_dim: int = CANONICAL_FEATURE_DIM,
    groups_num: int = CANONICAL_G,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Validate the canonical bag contract and return batched tensors.

    Accepts torch or numpy inputs in [N,D]/[N,2] (raw) or [1,N,D]/[1,N,2]
    (already batched; batch size must be 1). Features are converted to float32
    exactly once here. Coordinates MUST already be signed int64 — any other
    dtype (int8/16/32, unsigned, float, bool, object) is rejected, never
    coerced, and they are never cast before KMeans.

    Returns (features_b [1,N,D] float32, coords_b [1,N,2] int64,
             coords_np [N,2] int64) — coords_np is the sklearn-fit boundary.
    """
    ft = _to_torch(features, "features", on_cpu=False)
    ct = _to_torch(coords, "coords", on_cpu=False)

    if ft.dim() not in (2, 3):
        raise InputContractError(
            f"features rank {ft.dim()} not in {{2,3}}; expected [N,D] or [1,N,D]"
        )
    if ct.dim() not in (2, 3):
        raise InputContractError(
            f"coords rank {ct.dim()} not in {{2,3}}; expected [N,2] or [1,N,2]"
        )
    if ft.dim() == 3 and ft.shape[0] != 1:
        raise InputContractError(
            f"features batch size {ft.shape[0]} != 1 (one slide per batch)"
        )
    if ct.dim() == 3 and ct.shape[0] != 1:
        raise InputContractError(
            f"coords batch size {ct.shape[0]} != 1 (one slide per batch)"
        )

    ft = ft[0] if ft.dim() == 3 else ft          # [N,D]
    ct = ct[0] if ct.dim() == 3 else ct          # [N,2]

    N_f, D = ft.shape
    N_c, W = ct.shape
    if N_f != N_c:
        raise InputContractError(
            f"feature row count {N_f} != coordinate row count {N_c}"
        )
    if N_f == 0:
        raise InputContractError("empty bag (N=0) is not groupable")
    if N_f < int(groups_num):
        raise InputContractError(
            f"N={N_f} < G={int(groups_num)}: never silently use min(G, N)"
        )
    if W != COORD_WIDTH:
        raise InputContractError(
            f"coordinate width {W} != {COORD_WIDTH}"
        )
    if D != expected_feature_dim:
        raise InputContractError(
            f"feature dim {D} != expected {expected_feature_dim}"
        )
    if not torch.is_floating_point(ft):
        raise InputContractError(
            f"features dtype {ft.dtype} is not floating; canonical features "
            "must be convertible to float32"
        )
    if ct.dtype != torch.int64:
        raise InputContractError(
            f"coords dtype {ct.dtype} is not exactly int64; coordinates must "
            "be stored signed int64 values and are never coerced from "
            "int8/16/32/unsigned/float/bool/object"
        )
    if not torch.isfinite(ft).all():
        raise InputContractError("features contain non-finite values (NaN/Inf)")
    if not torch.isfinite(ct).all():
        raise InputContractError("coords contain non-finite values (NaN/Inf)")

    features_b = ft.to(dtype=torch.float32).unsqueeze(0)  # [1,N,D] exactly once
    coords_b = ct.unsqueeze(0)                            # [1,N,2] already int64
    coords_np = coords_b[0].detach().cpu().numpy()
    return features_b, coords_b, coords_np


# ---------------------------------------------------------------------------
# Internal (noncanonical) grouping primitive — isolated for unit testing.
# The canonical route (canonical_group_wsi) locks every parameter; production
# never sets non-default values on this engine.
# ---------------------------------------------------------------------------
class _GroupingEngine:
    def __init__(
        self,
        groups_num: int = CANONICAL_G,
        random_state: int = CANONICAL_RANDOM_STATE,
        n_init: str = CANONICAL_N_INIT,
        expected_feature_dim: int = CANONICAL_FEATURE_DIM,
        algorithm: str = CANONICAL_KMEANS_ALGORITHM,
    ) -> None:
        self.groups_num = int(groups_num)
        self.random_state = int(random_state)
        self.n_init = n_init
        self.expected_feature_dim = int(expected_feature_dim)
        self.algorithm = algorithm

    # -- KMeans fit boundary: coordinates MUST reach .fit() as int64 ---------
    def _fit_kmeans(self, coords_np: np.ndarray) -> np.ndarray:
        if coords_np.dtype != np.int64:
            raise GroupingContractError(
                f"KMeans fit boundary requires int64 coords, got {coords_np.dtype}"
            )
        km = KMeans(
            n_clusters=self.groups_num,
            random_state=self.random_state,
            n_init=self.n_init,
            algorithm=self.algorithm,
        )
        return km.fit(coords_np).labels_.astype(np.int64)

    # -- shape-safe index construction --------------------------------------
    def indicer(self, labels: np.ndarray) -> list[np.ndarray]:
        if labels.ndim != 1:
            raise GroupingContractError(
                f"labels must be 1-D, got {labels.ndim}D"
            )
        if labels.dtype != np.int64:
            raise GroupingContractError(
                f"labels must be int64, got {labels.dtype}"
            )
        N = labels.shape[0]
        if N == 0:
            raise GroupingContractError("cannot build indices for empty labels")
        if int(labels.min()) < 0 or int(labels.max()) >= self.groups_num:
            raise GroupingContractError(
                f"labels outside [0, {self.groups_num-1}]"
            )
        present = set(np.unique(labels).tolist())
        if len(present) != self.groups_num:
            raise GroupingContractError(
                f"not every group ID is represented: got {sorted(present)}"
            )
        indices = [np.flatnonzero(labels == g) for g in range(self.groups_num)]
        for g, idx in enumerate(indices):
            if idx.shape[0] == 0:
                raise GroupingContractError(
                    f"group {g} is empty; empty groups are rejected, not repaired"
                )
        concat = np.concatenate(indices)
        if concat.shape[0] != N or np.unique(concat).shape[0] != N:
            raise GroupingContractError(
                "indices do not partition every patch exactly once"
            )
        return indices

    # -- subbag construction (always [1, N_g, D]) ----------------------------
    def make_subbags(
        self,
        idx: Sequence[np.ndarray],
        features_b: torch.Tensor,
    ) -> list[torch.Tensor]:
        if features_b.dim() != 3 or features_b.shape[0] != 1:
            raise GroupingContractError(
                f"features must be [1,N,D] to build subbags, got {tuple(features_b.shape)}"
            )
        feats = features_b[0]  # [N,D]
        subbags: list[torch.Tensor] = []
        for indices in idx:
            if indices.shape[0] == 0:
                raise GroupingContractError("empty group must be rejected, not repaired")
            subbags.append(feats[indices].unsqueeze(0))  # [N_g,D] -> [1,N_g,D]
        return subbags

    @staticmethod
    def _fingerprint(labels: np.ndarray) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(labels, dtype=np.int64).tobytes())
        return h.hexdigest()

    def _group_from_validated(
        self, features_b: torch.Tensor, coords_np: np.ndarray
    ) -> GroupingResult:
        if coords_np.shape[0] < self.groups_num:
            raise GroupingContractError(
                f"N={coords_np.shape[0]} < G={self.groups_num} at the grouping "
                "boundary (validated with the grouping instance's own G)"
            )
        labels = self._fit_kmeans(coords_np)
        indices = self.indicer(labels)
        subbags = self.make_subbags(indices, features_b)
        result = GroupingResult(
            labels=labels,
            ordered_indices=indices,
            subbags=subbags,
            fingerprint=self._fingerprint(labels),
        )
        result.validate(self.groups_num)
        return result

    def group_wsi(self, features: Any, coords: Any) -> GroupingResult:
        features_b, _coords_b, coords_np = validate_and_batch_input(
            features, coords, self.expected_feature_dim, groups_num=self.groups_num
        )
        return self._group_from_validated(features_b, coords_np)


# ---------------------------------------------------------------------------
# Versioned, data-only grouping cache (NPZ + JSON bytes, allow_pickle=False)
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _payload_sha256(
    labels: np.ndarray, offsets: np.ndarray, order_indices: np.ndarray
) -> str:
    """Deterministic SHA-256 over canonical serialized labels/offsets/indices."""
    h = hashlib.sha256()
    for arr in (labels, offsets, order_indices):
        h.update(np.ascontiguousarray(arr, dtype=np.int64).tobytes())
    return h.hexdigest()


class GroupingCache:
    def __init__(self, cache_root: os.PathLike | str, rebuild: bool = False):
        root = str(cache_root)
        if root.endswith(".pkl") or root.endswith(".pickle"):
            raise LegacyPickleCacheError(
                f"legacy pickle cache {root!r} is not supported; use a versioned "
                "NPZ cache directory (regenerate with rebuild=True in a cache root)"
            )
        self.root = Path(root)
        self.rebuild = bool(rebuild)

    @staticmethod
    def _normalize_slide_id(slide_id: Any) -> str:
        return os.path.basename(str(slide_id))

    def cache_path_for(self, slide_id: Any) -> Path:
        return self.root / f"{self._normalize_slide_id(slide_id)}.npz"

    def build_identity(
        self,
        slide_id: Any,
        features_b: torch.Tensor,
        coords_b: torch.Tensor,
        groups_num: int,
        random_state: int,
        n_init: str,
        algorithm: str = CANONICAL_KMEANS_ALGORITHM,
        numpy_version: Optional[str] = None,
        sklearn_version: Optional[str] = None,
        cache_schema_version: str = CACHE_SCHEMA_VERSION,
        grouping_impl_version: str = GROUPING_IMPL_VERSION,
    ) -> dict[str, Any]:
        import sklearn
        nv = numpy_version if numpy_version is not None else np.__version__
        sv = sklearn_version if sklearn_version is not None else sklearn.__version__
        return {
            "cache_schema_version": cache_schema_version,
            "grouping_impl_version": grouping_impl_version,
            "normalized_slide_id": self._normalize_slide_id(slide_id),
            "feature_sha256": _sha256_bytes(
                features_b.detach().cpu().numpy().tobytes()
            ),
            "coord_sha256": _sha256_bytes(
                coords_b.detach().cpu().numpy().tobytes()
            ),
            "feature_shape": list(features_b.shape),
            "feature_dtype": str(features_b.dtype),
            "coord_shape": list(coords_b.shape),
            "coord_dtype": str(coords_b.dtype),
            "groups_num": int(groups_num),
            "random_state": int(random_state),
            "n_init": str(n_init),
            "algorithm": str(algorithm),
            "n_init_resolved_note": (
                "sklearn resolves n_init='auto' internally at fit time; the "
                "verbatim locked value is recorded for identity"
            ),
            "numpy_version": nv,
            "sklearn_version": sv,
        }

    def write(
        self,
        slide_id: Any,
        features_b: torch.Tensor,
        coords_b: torch.Tensor,
        result: GroupingResult,
        groups_num: int,
        random_state: int,
        n_init: str,
        algorithm: str = CANONICAL_KMEANS_ALGORITHM,
        numpy_version: Optional[str] = None,
        sklearn_version: Optional[str] = None,
    ) -> Path:
        identity = self.build_identity(
            slide_id, features_b, coords_b, groups_num, random_state, n_init,
            algorithm=algorithm,
            numpy_version=numpy_version, sklearn_version=sklearn_version,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.cache_path_for(slide_id)
        offsets = np.concatenate(
            ([0], np.cumsum([len(i) for i in result.ordered_indices]))
        ).astype(np.int64)
        flat_indices = np.concatenate(result.ordered_indices).astype(np.int64)
        meta = dict(identity)
        meta["payload_sha256"] = _payload_sha256(
            result.labels.astype(np.int64), offsets, flat_indices
        )
        meta_json = json.dumps(meta, sort_keys=True).encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=str(self.root), suffix=".tmp.npz")
        os.close(fd)
        try:
            np.savez_compressed(
                tmp,
                labels=result.labels.astype(np.int64),
                order_offsets=offsets,
                order_indices=flat_indices,
                meta_bytes=np.frombuffer(meta_json, dtype=np.uint8),
            )
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return path

    def load(
        self,
        slide_id: Any,
        features_b: torch.Tensor,
        coords_b: torch.Tensor,
        groups_num: int,
        random_state: int,
        n_init: str,
        algorithm: str = CANONICAL_KMEANS_ALGORITHM,
        numpy_version: Optional[str] = None,
        sklearn_version: Optional[str] = None,
        cache_schema_version: str = CACHE_SCHEMA_VERSION,
        grouping_impl_version: str = GROUPING_IMPL_VERSION,
    ) -> GroupingResult:
        """Load and fully re-validate a cache entry. Stale/corrupt -> raise."""
        path = self.cache_path_for(slide_id)
        if not path.is_file():
            raise CacheContractError(f"cache file missing: {path}")
        if path.name.endswith(".pkl") or path.name.endswith(".pickle"):
            raise LegacyPickleCacheError(
                f"legacy pickle cache {path.name!r} must not be loaded; "
                "regenerate with the versioned NPZ cache"
            )
        try:
            with np.load(path, allow_pickle=False) as z:
                member_set = set(z.files)
                if member_set != _REQUIRED_MEMBER_SET:
                    raise CacheContractError(
                        f"cache member set {sorted(member_set)} != required "
                        f"{sorted(_REQUIRED_MEMBER_SET)}: {path}"
                    )
                labels = np.asarray(z["labels"])
                offsets = np.asarray(z["order_offsets"])
                order_indices = np.asarray(z["order_indices"])
                meta_bytes = np.asarray(z["meta_bytes"])
        except CacheContractError:
            raise
        except Exception as exc:  # noqa: BLE001 — every load failure is corruption
            raise CacheContractError(f"cache unreadable or corrupt: {path} ({exc})")

        if meta_bytes.dtype != np.uint8 or meta_bytes.ndim != 1:
            raise CacheContractError(
                f"cache meta_bytes must be uint8 1-D, got {meta_bytes.dtype} "
                f"{meta_bytes.ndim}D: {path}"
            )
        try:
            stored = json.loads(bytes(meta_bytes).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise CacheContractError(
                f"cache metadata is malformed (not valid UTF-8 JSON): {path} ({exc})"
            )

        if not isinstance(stored, dict):
            raise CacheContractError(f"cache metadata is not a JSON object: {path}")
        if set(stored.keys()) != set(REQUIRED_META_KEYS):
            raise CacheContractError(
                f"cache metadata keys {sorted(stored.keys())} != required "
                f"{sorted(REQUIRED_META_KEYS)}: {path}"
            )
        expected = self.build_identity(
            slide_id, features_b, coords_b, groups_num, random_state, n_init,
            algorithm=algorithm,
            numpy_version=numpy_version, sklearn_version=sklearn_version,
            cache_schema_version=cache_schema_version,
            grouping_impl_version=grouping_impl_version,
        )
        for key in REQUIRED_IDENTITY_FIELDS:
            if stored.get(key) != expected[key]:
                raise CacheContractError(
                    f"cache identity mismatch on {key!r}: stored="
                    f"{stored.get(key)!r}, expected={expected[key]!r} ({path})"
                )

        self._validate_arrays(labels, offsets, order_indices, groups_num, path)

        recomputed = _payload_sha256(labels, offsets, order_indices)
        if stored.get("payload_sha256") != recomputed:
            raise CacheContractError(
                f"cache payload SHA-256 mismatch: stored="
                f"{stored.get('payload_sha256')!r}, recomputed={recomputed!r} "
                f"({path})"
            )

        # Reconstruct subbags from the CURRENT validated feature tensor.
        indices: list[np.ndarray] = []
        for g in range(groups_num):
            lo, hi = int(offsets[g]), int(offsets[g + 1])
            indices.append(order_indices[lo:hi].astype(np.int64, copy=False))
        feats = features_b[0]
        subbags = [feats[i].unsqueeze(0) for i in indices]
        result = GroupingResult(
            labels=labels.astype(np.int64, copy=False),
            ordered_indices=indices,
            subbags=subbags,
            fingerprint=_GroupingEngine._fingerprint(labels),
        )
        result.validate(groups_num)
        return result

    def _validate_arrays(
        self,
        labels: np.ndarray,
        offsets: np.ndarray,
        order_indices: np.ndarray,
        groups_num: int,
        path: Path,
    ) -> None:
        if labels.ndim != 1 or labels.dtype != np.int64:
            raise CacheContractError(
                f"cache labels must be int64 1-D: {path}"
            )
        if (
            offsets.ndim != 1
            or offsets.shape[0] != groups_num + 1
            or offsets.dtype != np.int64
        ):
            raise CacheContractError(
                f"cache order_offsets must be int64 1-D length {groups_num+1}: {path}"
            )
        if order_indices.ndim != 1 or order_indices.dtype != np.int64:
            raise CacheContractError(
                f"cache order_indices must be int64 1-D: {path}"
            )
        N = int(labels.shape[0])
        if N == 0:
            raise CacheContractError(f"cache labels empty (N=0): {path}")
        if int(offsets[0]) != 0 or int(offsets[-1]) != N:
            raise CacheContractError(
                f"cache offsets do not span [0, N={N}]: {path}"
            )
        if np.any(np.diff(offsets) <= 0):
            raise CacheContractError(
                f"cache offsets must be strictly increasing (all groups "
                f"nonempty): {path}"
            )
        if order_indices.shape[0] != N:
            raise CacheContractError(
                f"cache order_indices length {order_indices.shape[0]} != N={N}: {path}"
            )
        if int(order_indices.min()) < 0 or int(order_indices.max()) >= N:
            raise CacheContractError(
                f"cache order_indices outside [0, N={N}]: {path}"
            )
        if np.unique(order_indices).shape[0] != N:
            raise CacheContractError(
                f"cache order_indices are not a one-to-one partition: {path}"
            )
        if int(labels.min()) < 0 or int(labels.max()) >= groups_num:
            raise CacheContractError(
                f"cache labels outside [0, {groups_num-1}]: {path}"
            )
        present = set(np.unique(labels).tolist())
        if len(present) != groups_num:
            raise CacheContractError(
                f"cache labels do not cover every group ID: {path}"
            )
        for g in range(groups_num):
            lo, hi = int(offsets[g]), int(offsets[g + 1])
            segment = order_indices[lo:hi]
            expected = np.flatnonzero(labels == g)
            if not np.array_equal(segment, expected):
                raise CacheContractError(
                    f"group {g} index segment != flatnonzero(labels=={g}): {path}"
                )


# ---------------------------------------------------------------------------
# Frozen canonical entry point (used by core_ours / run_ours / datasets)
# ---------------------------------------------------------------------------
def _assert_frozen_canonical_params(
    *,
    groups_num: int,
    random_state: int,
    n_init: str,
    algorithm: str,
    expected_feature_dim: int,
) -> None:
    if int(groups_num) != CANONICAL_G:
        raise InputContractError(
            f"canonical grouping is frozen at G={CANONICAL_G}; got "
            f"groups_num={groups_num}"
        )
    if int(random_state) != CANONICAL_RANDOM_STATE:
        raise InputContractError(
            f"canonical grouping is frozen at random_state="
            f"{CANONICAL_RANDOM_STATE}; got {random_state}"
        )
    if n_init != CANONICAL_N_INIT:
        raise InputContractError(
            f"canonical grouping is frozen at n_init={CANONICAL_N_INIT!r}; "
            f"got {n_init!r}"
        )
    if algorithm != CANONICAL_KMEANS_ALGORITHM:
        raise InputContractError(
            f"canonical grouping is frozen at algorithm="
            f"{CANONICAL_KMEANS_ALGORITHM!r}; got {algorithm!r}"
        )
    if int(expected_feature_dim) != CANONICAL_FEATURE_DIM:
        raise InputContractError(
            f"canonical grouping is frozen at expected_feature_dim="
            f"{CANONICAL_FEATURE_DIM}; got {expected_feature_dim}"
        )


def canonical_group_wsi(
    features: Any,
    coords: Any,
    slide_id: Any = None,
    cache_root: os.PathLike | str | None = None,
    rebuild: bool = False,
    groups_num: int = CANONICAL_G,
    random_state: int = CANONICAL_RANDOM_STATE,
    n_init: str = CANONICAL_N_INIT,
    algorithm: str = CANONICAL_KMEANS_ALGORITHM,
    expected_feature_dim: int = CANONICAL_FEATURE_DIM,
    numpy_version: Optional[str] = None,
    sklearn_version: Optional[str] = None,
) -> GroupingResult:
    """Route a canonical coordinate-grouping call through the single API.

    The canonical route is FROZEN: any groups_num != 10, random_state != 0,
    n_init != "auto", algorithm != "lloyd", or expected_feature_dim != 1536 is
    rejected up front. A configurable, noncanonical grouping primitive for unit
    testing is available only as the internal _GroupingEngine (never called by
    production).

    If cache_root is None the cache is disabled (deterministic computation).
    Otherwise a versioned NPZ cache is consulted; a stale or corrupt entry is
    never used and, without rebuild=True, is reported as an error instead of
    being silently overwritten.
    """
    _assert_frozen_canonical_params(
        groups_num=groups_num, random_state=random_state, n_init=n_init,
        algorithm=algorithm, expected_feature_dim=expected_feature_dim,
    )
    grp = _GroupingEngine(
        groups_num=groups_num,
        random_state=random_state,
        n_init=n_init,
        expected_feature_dim=expected_feature_dim,
        algorithm=algorithm,
    )
    features_b, coords_b, coords_np = validate_and_batch_input(
        features, coords, expected_feature_dim, groups_num=groups_num
    )

    if cache_root is None:
        return grp._group_from_validated(features_b, coords_np)

    if slide_id is None:
        raise InputContractError(
            "slide_id is required when a grouping cache_root is provided"
        )
    cache = GroupingCache(cache_root, rebuild=rebuild)
    if cache.cache_path_for(slide_id).is_file():
        try:
            return cache.load(
                slide_id, features_b, coords_b, groups_num, random_state, n_init,
                algorithm=algorithm,
                numpy_version=numpy_version, sklearn_version=sklearn_version,
            )
        except CacheContractError as exc:
            if not rebuild:
                raise CacheContractError(
                    f"{exc} — use rebuild=True to regenerate the cache atomically"
                ) from exc
    result = grp._group_from_validated(features_b, coords_np)
    cache.write(
        slide_id, features_b, coords_b, result, groups_num, random_state, n_init,
        algorithm=algorithm,
        numpy_version=numpy_version, sklearn_version=sklearn_version,
    )
    return result


# ---------------------------------------------------------------------------
# Legacy pickle rejection (explicit opt-in points)
# ---------------------------------------------------------------------------
def reject_legacy_pkl(path: os.PathLike | str) -> None:
    p = str(path)
    if p.endswith(".pkl") or p.endswith(".pickle"):
        raise LegacyPickleCacheError(
            f"legacy pickle cache {p!r} is not supported. Regenerate a versioned "
            "NPZ cache under an explicit cache root (rebuild=True)."
        )