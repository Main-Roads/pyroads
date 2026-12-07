"""Aggregation codes understood by the native merge kernel, and index-label helpers."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

# The native kernels mark "nothing to aggregate" with this NaN (payload 1954,
# as in R's NA_real_), so it can become null for Polars while a NaN produced
# by arithmetic stays NaN. pandas sees an ordinary NaN either way.
MISSING_BITS = 0x7FF8_0000_0000_07A2
MISSING = float(np.array([MISSING_BITS], dtype=np.uint64).view(np.float64)[0])

AGG_KEEP_LONGEST = 2
AGG_AVERAGE = 3
AGG_LENGTH_WEIGHTED_AVERAGE = 4
AGG_LENGTH_WEIGHTED_PERCENTILE = 5
AGG_FIRST = 6
AGG_SUM_PROPORTION_OF_DATA = 7
AGG_SUM_PROPORTION_OF_TARGET = 8
AGG_SUM = 9
AGG_INDEX_OF_MAX = 10
AGG_INDEX_OF_MIN = 11
AGG_MIN = 12
AGG_MAX = 13


def missing_mask(values: np.ndarray) -> np.ndarray:
    """True where a float64 result from the native merge is the missing marker."""
    values = np.ascontiguousarray(values, dtype=np.float64)
    return values.view(np.uint64) == MISSING_BITS


def agg_type_code(aggregation: Any) -> Tuple[int, float]:
    """Return the native ``(type_code, percentile)`` for an :class:`Aggregation`."""
    percentile = aggregation.percentile if aggregation.percentile is not None else 0.0
    return aggregation.type.value, percentile


def native_original_indices(index: pd.Index) -> Tuple[Optional[np.ndarray], Optional[pd.Index]]:
    """Return non-negative int64 row ids for the native merge, plus the labels they stand for.

    ``First`` picks the overlapping row with the smallest id, and
    ``IndexOfMax``/``IndexOfMin`` return an id, so ids must preserve the
    meaning of the index:

    * a non-negative integer index is passed through unchanged;
    * any other numeric index is replaced by the rank of each label, so
      ``First`` still picks the smallest label (floats are not truncated and
      negative labels are not mistaken for "no match");
    * a non-numeric index is replaced by row positions, so ``First`` picks the
      first overlapping row.

    When ids are not the labels themselves, ``labels[id]`` gives the label.
    A default ``RangeIndex`` gives ``None``: row positions are the ids, and the
    native code derives them without an array.
    """
    if isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1:
        return None, None
    if len(index) == 0:
        return np.empty(0, dtype=np.int64), None
    if pd.api.types.is_numeric_dtype(index.dtype) and not pd.api.types.is_bool_dtype(index.dtype):
        values = index.to_numpy()
        if (
            pd.api.types.is_integer_dtype(index.dtype)
            and values.min() >= 0
            and values.max() <= np.iinfo(np.int64).max
        ):
            return values.astype(np.int64, copy=False), None
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(index), dtype=np.int64)
        ranks[order] = np.arange(len(index), dtype=np.int64)
        return ranks, index.take(order)
    return np.arange(len(index), dtype=np.int64), index


def labels_at_positions(labels: pd.Index, positions: np.ndarray) -> Any:
    """Map float ids from :func:`native_original_indices` (NaN for no match) to index labels."""
    found = ~np.isnan(positions)
    if pd.api.types.is_numeric_dtype(labels.dtype) and not pd.api.types.is_bool_dtype(labels.dtype):
        result = np.full(len(positions), np.nan, dtype=np.float64)
        result[found] = labels.to_numpy(dtype=np.float64)[positions[found].astype(np.int64)]
        return result
    result = np.full(len(positions), np.nan, dtype=object)
    result[found] = labels.to_numpy(dtype=object)[positions[found].astype(np.int64)]
    return pd.Series(result).infer_objects().array
