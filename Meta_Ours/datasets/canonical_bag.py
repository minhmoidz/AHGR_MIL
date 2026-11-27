"""
canonical_bag.py — Canonical bag loader boundary (R2A).

Single authoritative entry point for loading an H5 slide bag into the exact
canonical form consumed by utils.canonical_grouping.validate_and_batch_input:

    features: float32 [N, D]   (raw, from H5)
    coords:   int64   [N, 2]   (raw, from H5)

The loader boundary guarantees that every grouping call site reads and batches
through the SAME validation contract (shape, dtype, finite values, N >= G),
so a slide produces identical subbags whether it is grouped by the training
loop, the validation loop, or a future prediction script.

This module contains NO bare .squeeze() calls, NO np.argwhere(...).squeeze(),
NO joblib/pickle, and NO absolute-path hacks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from utils.canonical_grouping import (
    CANONICAL_FEATURE_DIM,
    CANONICAL_G,
    CANONICAL_N_INIT,
    CANONICAL_RANDOM_STATE,
    COORD_WIDTH,
    CanonicalGroupingError,
    InputContractError,
    validate_and_batch_input,
)


@dataclass(frozen=True)
class CanonicalBag:
    """A validated slide bag in canonical (raw, unbatched) form."""

    slide_id: str
    features: np.ndarray     # float32 [N, D]
    coords: np.ndarray       # int64 [N, 2]
    expected_feature_dim: int = CANONICAL_FEATURE_DIM

    @property
    def N(self) -> int:
        return int(self.features.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])

    def to_batched(self) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Return (features_b [1,N,D] float32, coords_b [1,N,2] int64,
        coords_np [N,2] int64) via the shared validation contract."""
        return validate_and_batch_input(
            self.features,
            self.coords,
            expected_feature_dim=self.expected_feature_dim,
            groups_num=CANONICAL_G,
        )


class H5BagLoadError(CanonicalGroupingError):
    """The H5 file is not a canonical slide bag (missing keys / bad shape)."""


def _require_has_key(h5, key: str, h5_path: str) -> Any:
    if key not in h5:
        raise H5BagLoadError(f"H5 {h5_path!r} is missing required key {key!r}")
    return h5[key]


def load_canonical_bag(
    h5_path: os.PathLike | str,
    slide_id: Any = None,
    expected_feature_dim: int = CANONICAL_FEATURE_DIM,
) -> CanonicalBag:
    """Load one H5 slide bag through the canonical boundary.

    Reads 'features' and 'coords' datasets, squeezes nothing, casts nothing
    silently: features become float32 [N,D] and coords become int64 [N,2] via
    validate_and_batch_input, which raises InputContractError on any violation.

    expected_feature_dim is pinned to CANONICAL_FEATURE_DIM (1536) by default
    and is NEVER inferred from the bag's own dimension. A non-1536 value is
    allowed only through this explicitly named testing/noncanonical parameter
    (production never passes it).
    """
    import h5py

    path = str(h5_path)
    if not os.path.isfile(path):
        raise H5BagLoadError(f"H5 file not found: {path!r}")

    with h5py.File(path, "r") as hf:
        feat_ds = _require_has_key(hf, "features", path)
        coord_ds = _require_has_key(hf, "coords", path)
        features = np.asarray(feat_ds[:])
        coords = np.asarray(coord_ds[:])

    if features.ndim != 2:
        raise InputContractError(
            f"canonical bag features must be [N,D], got {features.shape} "
            f"({path!r})"
        )
    if coords.ndim != 2:
        raise InputContractError(
            f"canonical bag coords must be [N,2], got {coords.shape} ({path!r})"
        )
    if coords.shape[1] != COORD_WIDTH:
        raise InputContractError(
            f"canonical bag coords width {coords.shape[1]} != {COORD_WIDTH} "
            f"({path!r})"
        )
    if features.shape[0] != coords.shape[0]:
        raise InputContractError(
            f"canonical bag row mismatch: features {features.shape[0]} != "
            f"coords {coords.shape[0]} ({path!r})"
        )
    if expected_feature_dim is not None and features.shape[1] != expected_feature_dim:
        raise InputContractError(
            f"canonical bag feature dim {features.shape[1]} != expected "
            f"{expected_feature_dim} ({path!r})"
        )

    # Route through the shared validation to get exact dtype/finite guarantees.
    try:
        features_b, coords_b, _ = validate_and_batch_input(
            features, coords,
            expected_feature_dim=expected_feature_dim,
            groups_num=CANONICAL_G,
        )
    except InputContractError as exc:
        raise InputContractError(f"{exc} ({path!r})") from exc

    if slide_id is None:
        slide_id = os.path.splitext(os.path.basename(path))[0]

    return CanonicalBag(
        slide_id=str(slide_id),
        features=features_b[0].detach().cpu().numpy().astype(np.float32, copy=False),
        coords=coords_b[0].detach().cpu().numpy().astype(np.int64, copy=False),
        expected_feature_dim=int(expected_feature_dim),
    )
