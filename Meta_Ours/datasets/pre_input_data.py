"""
pre_input_data.py — Thin compatibility adapter (R2A).

This module is kept as a drop-in shim for the legacy `grouping` class so that
out-of-scope tooling (utils/generate_heatmaps.py, tests/verify_h5_shapes.py,
train_candidate_e_fold.py) keeps working. It contains NO KMeans/grouping logic
of its own: every call delegates to the single authoritative implementation in
utils/canonical_grouping.py.

Retired in R2A:
  * /ICCV_GMMamba/ absolute-path sys.path hack        -> removed
  * joblib/pickle grouping caches (*.pkl)             -> removed (rejected)
  * bare .squeeze() / np.argwhere(...).squeeze()      -> removed
  * embedding / random / sequential / idx grouping    -> UnsupportedGroupingModeError
  * coordinate-normalization grouping (c_norm=True)   -> UnsupportedGroupingModeError
"""

from __future__ import annotations

import os
from typing import Any

from utils.canonical_grouping import (
    _GroupingEngine,
    UnsupportedGroupingModeError,
)


class grouping:
    """Canonical grouping adapter. See utils.canonical_grouping for details."""

    def __init__(self, groups_num):
        self.groups_num = int(groups_num)

    def indicer(self, labels):
        return _GroupingEngine(groups_num=self.groups_num).indicer(labels)

    def make_subbags(self, idx, features):
        return _GroupingEngine(groups_num=self.groups_num).make_subbags(idx, features)

    def coords_grouping(self, coords, features, c_norm=False):
        """Coordinate KMeans grouping via the canonical implementation.

        Legacy call order is (coords, features); _GroupingEngine.group_wsi takes
        (features, coords). Shape handling (raw [N,2]/[N,D] or batched
        [1,N,2]/[1,N,D]) is performed by the shared validation contract.
        """
        if c_norm:
            raise UnsupportedGroupingModeError(
                "coords_grouping(c_norm=True) is retired in R2A: coordinate "
                "normalization before KMeans is not a canonical grouping mode. "
                "Group raw integer coordinates with the default canonical path."
            )
        result = _GroupingEngine(groups_num=self.groups_num).group_wsi(features, coords)
        return result.subbags

    def embedding_grouping(self, features):
        raise UnsupportedGroupingModeError(
            "embedding_grouping (KMeans on feature vectors) is retired in R2A; "
            "only coordinate KMeans grouping is canonical."
        )

    def random_grouping(self, features):
        raise UnsupportedGroupingModeError(
            "random_grouping is retired in R2A; only coordinate KMeans "
            "grouping is canonical."
        )

    def seqential_grouping(self, features):
        raise UnsupportedGroupingModeError(
            "seqential_grouping is retired in R2A; only coordinate KMeans "
            "grouping is canonical."
        )

    def idx_grouping(self, idx, features):
        raise UnsupportedGroupingModeError(
            "idx_grouping (external cluster-index grouping) is retired in R2A; "
            "only coordinate KMeans grouping is canonical."
        )

    def coords_nomlize(self, coords):
        raise UnsupportedGroupingModeError(
            "coords_nomlize is retired in R2A; coordinates must remain raw "
            "integer values through the canonical boundary."
        )