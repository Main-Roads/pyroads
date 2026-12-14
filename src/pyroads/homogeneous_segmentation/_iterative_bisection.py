"""Shared driver for the MCV and SHS homogeneous segmentation methods."""

from typing import Any, Callable, Literal, Optional

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._cumulative_p import cumulative_p
from ._cumulative_q import cumulative_q
from pyroads import _threads
from pyroads._backend import native
from pyroads._dataframe import supports_pandas_and_polars
from pyroads.segmenter._util import _native_frames as frames

from ._optimal_bisections import optimal_bisections


def segment_ids_by_iterative_bisection(
    data: Any,
    measure: tuple[str, str],
    variable_column_names: list[str],
    allowed_segment_length_range: Any,
    cumulative_split_statistic: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    goal: Literal["min", "max"],
    n_jobs: Optional[int] = None,
) -> Any:
    """Bisect the rows, sorted by measure start, until no segment exceeds the maximum length.

    Returns 1-based segment ids aligned with ``data.index`` (for a Polars
    ``data``, a Polars Series in row order). Rows with a missing value in
    ``variable_column_names`` are left out of the segmentation and get
    ``<NA>`` (the result then has the nullable ``Int64`` dtype; null for
    Polars); otherwise the result is ``int64``.
    """
    kind = frames.kind_of(data)
    n_threads = _threads.resolve(n_jobs)
    columns = [*measure, *variable_column_names]
    if cumulative_split_statistic not in (cumulative_p, cumulative_q) or not all(
        frames.is_numeric(data, name) for name in columns
    ):
        return _by_pandas(
            data, measure, variable_column_names, allowed_segment_length_range, cumulative_split_statistic, goal, n_threads
        )
    rows = native.homogeneous_rows(
        frames.table(kind, frames.measure_columns(kind, data, columns)), allowed_segment_length_range is None
    )
    lengths = rows.lengths()
    if lengths is None:
        # Automatic limits on finite data: no split, so both bounds are unused.
        split = False
        min_allowed_length = max_allowed_length = 0.0
    else:
        # pandas reductions, so the totals compare as they always have.
        length_series = pd.Series(lengths, copy=False)
        total = length_series.sum()
        if allowed_segment_length_range is None:
            allowed_segment_length_range = (length_series.min(), total)
        min_allowed_length, max_allowed_length = allowed_segment_length_range
        split = not total <= max_allowed_length
    if split and not rows.supported:
        return _by_pandas(
            data, measure, variable_column_names, allowed_segment_length_range, cumulative_split_statistic, goal, n_threads
        )
    ids = rows.segment_ids(
        split,
        float(min_allowed_length),
        float(max_allowed_length),
        0 if cumulative_split_statistic is cumulative_p else 1,
        0 if goal == "min" else 1,
        n_threads,
    )
    kept = ids > 0
    if kind == "polars":
        import polars as pl

        result = pl.Series("", ids, dtype=pl.Int64)
        return result if kept.all() else result.scatter(np.flatnonzero(~kept), None)
    if kept.all():
        return pd.Series(ids, index=data.index)
    return pd.Series(pd.arrays.IntegerArray(ids, ~kept), index=data.index)


def _segment_ids_by_pandas(
    data: Any,
    measure: tuple[str, str],
    variable_column_names: list[str],
    allowed_segment_length_range: Any,
    cumulative_split_statistic: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    goal: Literal["min", "max"],
    n_threads: int = 0,
) -> pd.Series:
    """The pandas implementation, for rows the native one does not take:
    non-numeric columns, measures with ties or non-finite lengths."""
    measure_start, measure_end = measure
    frame = (
        data
        .reset_index(drop=True)
        .dropna(subset=variable_column_names)
        .sort_values(by=measure_start)
    )
    positions = frame.index.to_numpy()
    # Round to remove floating-point noise from small lengths.
    length_series = (frame[measure_end] - frame[measure_start]).round(decimals=10).reset_index(drop=True)
    length = length_series.to_numpy(dtype=np.float64)
    row_count = len(length)

    if allowed_segment_length_range is None:
        allowed_segment_length_range = (length_series.min(), length_series.sum())
    min_allowed_length, max_allowed_length = allowed_segment_length_range

    if length_series.sum() <= max_allowed_length:
        segment_id = np.ones(row_count, dtype=np.int64)
        return _aligned(data, positions, segment_id)

    variables = frame[variable_column_names].values.transpose()

    def bisect(start: int, end: int) -> npt.NDArray[np.int64]:
        """Split positions strictly inside rows ``start:end`` (empty if it cannot be split)."""
        if end - start < 2:
            return np.empty(0, dtype=np.int64)
        splits = optimal_bisections(
            variables=variables[:, start:end],
            length=length[start:end],
            minimum_segment_length=min_allowed_length,
            cumulative_split_statistic=cumulative_split_statistic,
            goal=goal,
        ) + start
        return splits[(splits > start) & (splits < end)]

    segment_lengths = _SegmentLengths(length_series)
    if (
        segment_lengths.prefix is not None
        and cumulative_split_statistic in (cumulative_p, cumulative_q)
        and row_count >= 2
    ):
        # Each segment's bisection depends only on its own rows, so the
        # native kernel bisects parts recursively (in parallel) and reaches
        # the same splits as the loop below.
        splits = native.homogeneous_splits(
            np.ascontiguousarray(variables, dtype=np.float64),
            np.ascontiguousarray(length, dtype=np.float64),
            segment_lengths.prefix,
            float(min_allowed_length),
            float(max_allowed_length),
            0 if cumulative_split_statistic is cumulative_p else 1,
            0 if goal == "min" else 1,
            n_threads,
        )
        boundaries = np.concatenate([[0], np.asarray(splits, dtype=np.int64), [row_count]])
        segment_id = np.repeat(np.arange(len(boundaries) - 1, dtype=np.int64), np.diff(boundaries)) + 1
        return _aligned(data, positions, segment_id)

    # Boundaries are the row positions where segments start, plus the row
    # count. Every segment longer than the maximum is bisected again until
    # none are left; a segment that cannot be split is kept as it is.
    boundaries = np.concatenate([[0], bisect(0, row_count), [row_count]]).astype(np.int64)
    segment_length = segment_lengths(boundaries, np.arange(len(boundaries) - 1))
    unsplittable = np.zeros(len(boundaries) - 1, dtype=bool)
    while True:
        too_long = np.flatnonzero((segment_length > max_allowed_length) & ~unsplittable)
        if len(too_long) == 0:
            break
        new_splits = [bisect(int(boundaries[segment]), int(boundaries[segment + 1])) for segment in too_long]
        unsplittable[too_long[[len(splits) == 0 for splits in new_splits]]] = True
        new_boundaries = np.sort(np.concatenate([boundaries, *new_splits])).astype(np.int64)
        # Only segments that were bisected need their length recomputed.
        parent = np.searchsorted(boundaries, new_boundaries[:-1], side="right") - 1
        was_split = np.zeros(len(boundaries) - 1, dtype=bool)
        was_split[too_long] = True
        changed = np.flatnonzero(was_split[parent] & ~unsplittable[parent])
        segment_length = segment_length[parent]
        segment_length[changed] = segment_lengths(new_boundaries, changed)
        unsplittable = unsplittable[parent]
        boundaries = new_boundaries

    segment_id = np.repeat(np.arange(len(boundaries) - 1, dtype=np.int64), np.diff(boundaries)) + 1
    return _aligned(data, positions, segment_id)


class _SegmentLengths:
    """Segment lengths rounded to 10 decimals, as ``Series.groupby(...).sum().round(10)``.

    Row lengths are already rounded to 10 decimals, so they are exact
    multiples of 1e-10 and can be summed exactly as integers with a prefix
    sum. Any accurate float sum of such values rounds to the same result, so
    this matches the pandas sum while costing O(1) per segment. Lengths that
    are not finite, or totals too large for the integer form, use pandas.
    """

    _UNITS = 1e10

    def __init__(self, length: pd.Series):
        self._length = length
        values = length.to_numpy(dtype=np.float64)
        self.prefix: npt.NDArray[np.int64] | None = None
        if np.isfinite(values).all() and np.abs(values).sum() * self._UNITS < 2.0**52:
            units = np.rint(values * self._UNITS).astype(np.int64)
            self.prefix = np.concatenate([[0], np.cumsum(units)])

    def __call__(self, boundaries: npt.NDArray[np.int64], segments: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        if len(segments) == 0:
            return np.empty(0, dtype=np.float64)
        starts = boundaries[segments]
        ends = boundaries[segments + 1]
        if self.prefix is not None:
            return np.round((self.prefix[ends] - self.prefix[starts]) / self._UNITS, 10)
        counts = ends - starts
        rows = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
        labels = np.repeat(np.arange(len(segments)), counts)
        return self._length.iloc[rows].groupby(labels).sum().round(10).to_numpy(dtype=np.float64)


def _aligned(data: Any, positions: npt.NDArray[np.int64], segment_id: npt.NDArray[np.int64]) -> pd.Series:
    """Place ids computed for the sorted rows at ``positions`` back in the original row order."""
    if len(positions) == len(data):
        result = np.empty(len(data), dtype=np.int64)
        result[positions] = segment_id
        return pd.Series(result, index=data.index)
    values = pd.array(np.full(len(data), pd.NA), dtype="Int64")
    values[positions] = segment_id
    return pd.Series(values, index=data.index)


_by_pandas = supports_pandas_and_polars(_segment_ids_by_pandas)
