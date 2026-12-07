"""Backend-agnostic grouped interval merge.

Both the pandas and Polars entry points reduce their inputs to flat NumPy
arrays plus a shared integer group id per row. All groups are then merged in a
single native call that groups the rows, releases the GIL and parallelises
across groups.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from pyroads._backend import native

from ._codes import MISSING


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
    n_groups = int(max(target_ids.max(initial=-1), data_ids.max(initial=-1))) + 1
    if n_groups == 0:
        return (
            np.full((len(numeric_values), n_target), MISSING, dtype=np.float64),
            np.full((len(category_codes), n_target), -1, dtype=np.int64),
        )

    # The native kernel groups, gathers and scatters back to target order itself.
    numeric, categorical = native.merge_groups(
        np.ascontiguousarray(target_ids, dtype=np.int64),
        np.ascontiguousarray(target_starts, dtype=np.float64),
        np.ascontiguousarray(target_ends, dtype=np.float64),
        np.ascontiguousarray(data_ids, dtype=np.int64),
        np.ascontiguousarray(data_starts, dtype=np.float64),
        np.ascontiguousarray(data_ends, dtype=np.float64),
        np.ascontiguousarray(original_indices, dtype=np.int64),
        [np.ascontiguousarray(values, dtype=np.float64) for values in numeric_values],
        np.asarray(agg_types, dtype=np.int64),
        np.asarray(percentiles, dtype=np.float64),
        [np.ascontiguousarray(codes, dtype=np.int64) for codes in category_codes],
        n_groups,
        n_threads,
    )
    return (
        np.asarray(numeric).reshape(len(numeric_values), n_target),
        np.asarray(categorical).reshape(len(category_codes), n_target),
    )
