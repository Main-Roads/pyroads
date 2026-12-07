"""Backend-agnostic grouped interval merge.

Both the pandas and Polars entry points reduce their inputs to flat NumPy
arrays plus a shared integer group id per row. Rows are stably sorted by group
id so every group occupies a contiguous slice, and all groups are then merged
in a single native call that releases the GIL and parallelises across groups.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from . import _numba_merge as kernels


def pandas_group_ids(
    target: pd.DataFrame, data: pd.DataFrame, join_left: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Label rows of both frames with shared group ids; missing keys get -1.

    Groups are numbered in order of first appearance, target rows first.
    """
    target_runs = _run_starts(target, join_left)
    data_runs = _run_starts(data, join_left)
    if target_runs is None or data_runs is None:
        keys = pd.concat([target.loc[:, join_left], data.loc[:, join_left]], ignore_index=True)
        ids = _ngroup(cast(pd.DataFrame, keys), join_left)
        return ids[: len(target)], ids[len(target) :]
    # Rows in a run share their key, and each run's first row is where its
    # key appears first, so numbering run starts numbers every row.
    keys = pd.concat(
        [target[join_left].iloc[target_runs], data[join_left].iloc[data_runs]],
        ignore_index=True,
    )
    run_ids = _ngroup(keys, join_left)
    return (
        _expand_runs(run_ids[: len(target_runs)], target_runs, len(target)),
        _expand_runs(run_ids[len(target_runs) :], data_runs, len(data)),
    )


def _ngroup(keys: pd.DataFrame, join_left: List[str]) -> np.ndarray:
    ids = keys.groupby(join_left, sort=False, dropna=True).ngroup()
    return ids.fillna(-1).to_numpy(dtype=np.int64)


def _run_starts(frame: pd.DataFrame, join_left: List[str]) -> Any:
    """Positions where any key differs from the previous row, or ``None`` if runs do not help.

    Adjacent values only count as equal when they really are, so a run never
    mixes groups; at worst a group is split into several runs.
    """
    rows = len(frame)
    starts = np.zeros(rows, dtype=bool)
    if rows == 0:
        return np.empty(0, dtype=np.int64)
    starts[0] = True
    for column in join_left:
        series = frame[column]
        if isinstance(series.dtype, pd.CategoricalDtype):
            values = series.cat.codes.to_numpy()
            starts[1:] |= values[1:] != values[:-1]
            continue
        values = series.to_numpy()
        changed: Any = None
        try:
            changed = values[1:] != values[:-1]
        except TypeError:
            pass
        if not (isinstance(changed, np.ndarray) and changed.dtype == np.bool_):
            changed = series.ne(series.shift()).to_numpy(dtype=bool, na_value=True)[1:]
        starts[1:] |= changed
    run_starts = np.flatnonzero(starts)
    # Unsorted keys give about one run per row; plain grouping is then cheaper.
    if len(run_starts) > rows // 2:
        return None
    return run_starts


def _expand_runs(run_ids: np.ndarray, run_starts: np.ndarray, rows: int) -> np.ndarray:
    return np.repeat(run_ids, np.diff(np.append(run_starts, rows)))


def polars_group_ids(target: Any, data: Any, join_left: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Polars equivalent of :func:`pandas_group_ids`."""
    import polars as pl

    try:
        keys = pl.concat(
            [target.select(join_left), data.select(join_left)], how="vertical_relaxed"
        )
    except (pl.exceptions.PolarsError, TypeError):
        # Key dtypes with no common supertype can never match.
        return (
            np.full(target.height, -1, dtype=np.int64),
            np.full(data.height, -1, dtype=np.int64),
        )
    has_missing_key = pl.any_horizontal([pl.col(column).is_null() for column in join_left])
    group_id = (
        pl.when(has_missing_key)
        .then(pl.lit(-1, dtype=pl.Int64))
        .otherwise(pl.struct(join_left).rank("dense").cast(pl.Int64) - 1)
    )
    # Rows usually come grouped. A dense rank depends only on the distinct
    # keys, so ranking the first row of each run of equal keys and repeating
    # it gives the same ids while sorting far fewer rows.
    run_id = keys.select(pl.struct(join_left).rle_id()).to_series()
    if keys.height and 2 * (int(run_id[-1]) + 1) <= keys.height:
        run_heads = keys.filter(run_id.is_first_distinct())
        run_ids = run_heads.select(group_id.alias("id")).to_series().to_numpy().astype(np.int64, copy=False)
        ids = run_ids[run_id.to_numpy()]
    else:
        ids = keys.select(group_id.alias("id")).to_series().to_numpy().astype(np.int64, copy=False)
    return ids[: target.height], ids[target.height :]


def factorize(values: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Return int64 codes (-1 for missing) and the matching unique values."""
    if isinstance(values, list):
        array = np.empty(len(values), dtype=object)
        array[:] = values
        values = array
    codes, uniques = pd.factorize(values, sort=False, use_na_sentinel=True)
    return codes.astype(np.int64, copy=False), np.asarray(uniques, dtype=object)


def polars_factorize(series: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Polars equivalent of :func:`factorize`."""
    import polars as pl

    if series.dtype != pl.String:
        return factorize(series.to_list())
    uniques = series.drop_nulls().unique(maintain_order=True)
    codes = series.replace_strict(
        uniques, np.arange(len(uniques)), default=-1, return_dtype=pl.Int64
    ).to_numpy()
    return codes.astype(np.int64, copy=False), np.asarray(uniques.to_list(), dtype=object)


def decode(codes: np.ndarray, uniques: np.ndarray) -> np.ndarray:
    """Map codes back to their values, with ``None`` for -1."""
    result = np.full(len(codes), None, dtype=object)
    valid = codes >= 0
    result[valid] = uniques[codes[valid]]
    return result


def _sort_by_group(ids: np.ndarray, n_groups: int) -> Tuple[Any, np.ndarray]:
    """Return the stable order of rows with a group (``None`` if already in order) and group offsets."""
    offsets = np.zeros(n_groups + 1, dtype=np.int64)
    if len(ids) == 0 or (ids[0] >= 0 and bool(np.all(ids[1:] >= ids[:-1]))):
        np.cumsum(np.bincount(ids, minlength=n_groups), out=offsets[1:])
        return None, offsets
    order = np.argsort(ids, kind="stable")
    order = order[np.searchsorted(ids[order], 0) :]
    np.cumsum(np.bincount(ids[order], minlength=n_groups), out=offsets[1:])
    return order, offsets


def _take(values: np.ndarray, order: Any) -> np.ndarray:
    return values if order is None else values[order]


def _stack(columns: Sequence[np.ndarray], order: Any, rows: int, dtype: Any) -> np.ndarray:
    stacked = np.empty((len(columns), rows), dtype=dtype)
    for position, column in enumerate(columns):
        stacked[position] = _take(column, order)
    return stacked


def merge_groups(
    target_ids: np.ndarray,
    target_starts: np.ndarray,
    target_ends: np.ndarray,
    data_ids: np.ndarray,
    data_starts: np.ndarray,
    data_ends: np.ndarray,
    original_indices: np.ndarray,
    numeric_values: Sequence[np.ndarray],
    agg_types: Sequence[int],
    percentiles: Sequence[float],
    category_codes: Sequence[np.ndarray] = (),
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge every group and return results in the original target row order.

    Returns a ``(n_numeric, n_target)`` float64 array and a
    ``(n_categorical, n_target)`` int64 array of category codes (-1 if none).
    """
    n_target = len(target_ids)

    def missing() -> Tuple[np.ndarray, np.ndarray]:
        return (
            np.full((len(numeric_values), n_target), np.nan, dtype=np.float64),
            np.full((len(category_codes), n_target), -1, dtype=np.int64),
        )

    n_groups = int(max(target_ids.max(initial=-1), data_ids.max(initial=-1))) + 1
    if n_groups == 0:
        return missing()

    agg_type_array = np.asarray(agg_types, dtype=np.int64)
    percentile_array = np.asarray(percentiles, dtype=np.float64)
    native_merge = getattr(kernels._rust_native, "merge_groups", None)
    if native_merge is not None:
        # The native kernel groups, gathers and scatters back to target order itself.
        numeric, categorical = native_merge(
            np.ascontiguousarray(target_ids, dtype=np.int64),
            np.ascontiguousarray(target_starts, dtype=np.float64),
            np.ascontiguousarray(target_ends, dtype=np.float64),
            np.ascontiguousarray(data_ids, dtype=np.int64),
            np.ascontiguousarray(data_starts, dtype=np.float64),
            np.ascontiguousarray(data_ends, dtype=np.float64),
            np.ascontiguousarray(original_indices, dtype=np.int64),
            [np.ascontiguousarray(values, dtype=np.float64) for values in numeric_values],
            agg_type_array,
            percentile_array,
            [np.ascontiguousarray(codes, dtype=np.int64) for codes in category_codes],
            n_groups,
            n_threads,
        )
        return (
            np.asarray(numeric).reshape(len(numeric_values), n_target),
            np.asarray(categorical).reshape(len(category_codes), n_target),
        )

    target_order, target_offsets = _sort_by_group(target_ids, n_groups)
    data_order, data_offsets = _sort_by_group(data_ids, n_groups)
    n_sorted_data = int(data_offsets[-1])
    sorted_target_starts = np.ascontiguousarray(_take(target_starts, target_order), dtype=np.float64)
    sorted_target_ends = np.ascontiguousarray(_take(target_ends, target_order), dtype=np.float64)
    sorted_data_starts = np.ascontiguousarray(_take(data_starts, data_order), dtype=np.float64)
    sorted_data_ends = np.ascontiguousarray(_take(data_ends, data_order), dtype=np.float64)
    sorted_original = np.ascontiguousarray(_take(original_indices, data_order), dtype=np.int64)
    numeric_matrix = _stack(numeric_values, data_order, n_sorted_data, np.float64)
    category_matrix = _stack(category_codes, data_order, n_sorted_data, np.int64)
    numeric_rows, categorical_rows = _merge_groups_python(
        sorted_target_starts,
        sorted_target_ends,
        target_offsets,
        sorted_data_starts,
        sorted_data_ends,
        data_offsets,
        sorted_original,
        numeric_matrix,
        agg_type_array,
        percentile_array,
        category_matrix,
    )
    if target_order is None:
        return np.ascontiguousarray(numeric_rows), np.ascontiguousarray(categorical_rows)
    numeric_out, categorical_out = missing()
    numeric_out[:, target_order] = numeric_rows
    categorical_out[:, target_order] = categorical_rows
    return numeric_out, categorical_out


def _merge_groups_python(
    target_starts: np.ndarray,
    target_ends: np.ndarray,
    target_offsets: np.ndarray,
    data_starts: np.ndarray,
    data_ends: np.ndarray,
    data_offsets: np.ndarray,
    original_indices: np.ndarray,
    numeric_matrix: np.ndarray,
    agg_types: np.ndarray,
    percentiles: np.ndarray,
    category_matrix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-group fallback used when the native ``merge_groups`` kernel is unavailable."""
    numeric_rows = np.full((len(numeric_matrix), len(target_starts)), np.nan, dtype=np.float64)
    categorical_rows = np.full((len(category_matrix), len(target_starts)), -1, dtype=np.int64)
    data_lengths = data_ends - data_starts
    target_lengths = target_ends - target_starts
    for group in range(len(target_offsets) - 1):
        target_first, target_last = int(target_offsets[group]), int(target_offsets[group + 1])
        data_first, data_last = int(data_offsets[group]), int(data_offsets[group + 1])
        if target_first == target_last or data_first == data_last:
            continue
        targets = slice(target_first, target_last)
        rows = slice(data_first, data_last)
        tgt_idx, data_idx, overlap_lens = kernels._find_overlapping_intervals_sorted(
            target_starts[targets], target_ends[targets], data_starts[rows], data_ends[rows]
        )
        if len(tgt_idx) == 0:
            continue
        n_targets = target_last - target_first
        for action, values in enumerate(numeric_matrix):
            numeric_rows[action, targets] = kernels._aggregate_all_targets_numeric(
                n_targets,
                tgt_idx,
                data_idx,
                overlap_lens,
                values[rows],
                data_lengths[rows],
                original_indices[rows],
                target_lengths[targets],
                int(agg_types[action]),
                float(percentiles[action]),
            )
        for action, codes in enumerate(category_matrix):
            group_codes = codes[rows].astype(object)
            group_codes[codes[rows] < 0] = None
            best = kernels._aggregate_keep_longest_categorical(
                n_targets, tgt_idx, data_idx, overlap_lens, group_codes
            )
            categorical_rows[action, targets] = [-1 if code is None else code for code in best]
    return numeric_rows, categorical_rows
