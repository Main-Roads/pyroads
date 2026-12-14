"""One native call for the whole merge, shared by pandas and Polars inputs.

The key, interval and value columns cross into the native code as Arrow
tables. Group ids, category codes and float views are built there, so no
Python-side grouping, factorizing or copying happens. Columns the native
encoder cannot read (mixed-type objects, dates, ...) are first factorized by
the caller's own library, which keeps their matching rules.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from pyroads import _edge
from pyroads._backend import native
from pyroads._dataframe import _infers_string

from . import _grouped
from ._codes import agg_type_code

Decoder = Callable[[np.ndarray], np.ndarray]


def _pandas_keys(target: pd.DataFrame, data: pd.DataFrame, join_left: Sequence[str]) -> Tuple[List[Any], List[Any]]:
    target_columns: List[Any] = []
    data_columns: List[Any] = []
    for name in join_left:
        target_key = _edge.encodable_or_none(_edge.pandas_arrow(target[name]))
        data_key = _edge.encodable_or_none(_edge.pandas_arrow(data[name]))
        if target_key is None or data_key is None:
            codes, _ = pd.factorize(pd.concat([target[name], data[name]], ignore_index=True))
            target_key, data_key = _edge.masked_codes(codes[: len(target)]), _edge.masked_codes(codes[len(target) :])
        target_columns.append(target_key)
        data_columns.append(data_key)
    return target_columns, data_columns


def _polars_keys(target: Any, data: Any, join_left: Sequence[str]) -> Tuple[List[Any], List[Any]]:
    import polars as pl

    target_columns: List[Any] = []
    data_columns: List[Any] = []
    for name in join_left:
        target_key, data_key = target[name], data[name]
        if not (_edge.polars_encodable(target_key.dtype) and _edge.polars_encodable(data_key.dtype)):
            try:
                keys = pl.concat([target.select(name), data.select(name)], how="vertical_relaxed")[name]
                codes = (keys.rank("dense").cast(pl.Int64) - 1).fill_null(-1).to_numpy().astype(np.int64)
            except (pl.exceptions.PolarsError, TypeError):
                # Key types with no common supertype can never match.
                codes = np.full(target.height + data.height, -1, dtype=np.int64)
            target_key = pl.Series(_edge.masked_codes(codes[: target.height]))
            data_key = pl.Series(_edge.masked_codes(codes[target.height :]))
        target_columns.append(target_key)
        data_columns.append(data_key)
    return target_columns, data_columns


def group_ids(kind: str, target: Any, data: Any, join_left: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """The group ids the merge uses (-1 for a missing key); for tests."""
    if kind == "polars":
        target_columns, data_columns = _polars_keys(target, data, join_left)
        tables = _edge.polars_table(target_columns), _edge.polars_table(data_columns)
    else:
        target_columns, data_columns = _pandas_keys(target, data, join_left)
        tables = _edge.pandas_table(target_columns), _edge.pandas_table(data_columns)
    target_ids, data_ids = native.group_ids(*tables, kind == "pandas")
    return np.asarray(target_ids), np.asarray(data_ids)


def _pandas_columns(
    target: pd.DataFrame, data: pd.DataFrame, join_left: Sequence[str], from_to: Tuple[str, str], values: Sequence[str],
    categorical: set,
) -> Tuple[List[Any], List[Any], Dict[str, Decoder]]:
    target_columns, data_columns = _pandas_keys(target, data, join_left)
    for frame, columns in ((target, target_columns), (data, data_columns)):
        columns.extend(_edge.pandas_arrow(frame[name]) for name in from_to)
    decoders: Dict[str, Decoder] = {}
    for name in values:
        column = _edge.pandas_arrow(data[name])
        if name in categorical:
            column = _edge.encodable_or_none(column)
            if column is None:
                codes, uniques = _grouped.factorize(data[name])
                column = _edge.masked_codes(codes)
                decoders[name] = lambda rows, codes=codes, uniques=uniques: uniques[codes[rows]]
            elif not (_infers_string() and _edge.is_text(column.type)):
                decoders[name] = lambda rows, series=data[name]: series.iloc[rows].to_numpy(dtype=object)
        data_columns.append(column)
    return target_columns, data_columns, decoders


def _polars_float(series: Any) -> Any:
    import polars as pl

    dtype = series.dtype
    return series if dtype.is_integer() or dtype.is_float() or dtype == pl.Boolean else series.cast(pl.Float64)


def _polars_columns(
    target: Any, data: Any, join_left: Sequence[str], from_to: Tuple[str, str], values: Sequence[str], categorical: set
) -> Tuple[List[Any], List[Any], Dict[str, Decoder]]:
    import polars as pl

    target_columns, data_columns = _polars_keys(target, data, join_left)
    for frame, columns in ((target, target_columns), (data, data_columns)):
        columns.extend(_polars_float(frame[name]) for name in from_to)
    decoders: Dict[str, Decoder] = {}
    for name in values:
        column = data[name]
        if name in categorical:
            if not _edge.polars_encodable(column.dtype):
                codes, uniques = _grouped.polars_factorize(column)
                column = pl.Series(_edge.masked_codes(codes))
                decoders[name] = lambda rows, codes=codes, uniques=uniques: uniques[codes[rows]]
        else:
            column = _polars_float(column)
        data_columns.append(column)
    return target_columns, data_columns, decoders


def _decode(kind: str, series: Any, codes: np.ndarray, first: np.ndarray, decoder: Optional[Decoder]) -> Any:
    if decoder is not None:
        return _grouped.decode(codes, decoder(first))
    # Compose the two takes before reading any strings. Null indices cover
    # unmatched targets, including an entirely empty source dictionary.
    rows = pc.take(pa.array(first), pa.array(codes, mask=codes < 0))
    if kind == "pandas":
        return pd.array(pc.take(series, rows), dtype="str")
    import polars as pl

    taken = series.gather(pl.Series(rows))
    return taken.cast(pl.String) if isinstance(series.dtype, (pl.Categorical, pl.Enum)) else taken


def merge(
    kind: str,
    target: Any,
    data: Any,
    join_left: List[str],
    from_to: Tuple[str, str],
    numeric_actions: Sequence[Any],
    categorical_actions: Sequence[Any],
    original_indices: Optional[np.ndarray],
    n_jobs: Optional[int],
) -> Tuple[np.ndarray, List[Any], int]:
    """Return numeric results ``(n_numeric, n_target)``, decoded categorical
    results (missing where nothing overlaps) and the number of groups.
    """
    values = list(dict.fromkeys(action.column_name for action in [*numeric_actions, *categorical_actions]))
    categorical = {action.column_name for action in categorical_actions}
    if kind == "polars":
        target_columns, data_columns, decoders = _polars_columns(target, data, join_left, from_to, values, categorical)
        target_table, data_table = _edge.polars_table(target_columns), _edge.polars_table(data_columns)
        n_target = target.height
    else:
        target_columns, data_columns, decoders = _pandas_columns(target, data, join_left, from_to, values, categorical)
        target_table, data_table = _edge.pandas_table(target_columns), _edge.pandas_table(data_columns)
        n_target = len(target)
    position = {name: index for index, name in enumerate(values)}
    agg_codes = [agg_type_code(action.aggregation) for action in numeric_actions]
    numeric, codes, first_rows, n_groups = native.merge_frames(
        target_table,
        data_table,
        len(join_left),
        [position[action.column_name] for action in numeric_actions],
        np.asarray([agg_type for agg_type, _ in agg_codes], dtype=np.int64),
        np.asarray([percentile for _, percentile in agg_codes], dtype=np.float64),
        [position[action.column_name] for action in categorical_actions],
        None if original_indices is None else np.ascontiguousarray(original_indices, dtype=np.int64),
        kind == "pandas",
        n_jobs or 0,
    )
    numeric = np.asarray(numeric).reshape(n_target, len(numeric_actions)).T
    codes = np.asarray(codes).reshape(n_target, len(categorical_actions)).T
    value_columns = data_columns[len(join_left) + 2:]
    categorical_results = [
        _decode(kind, value_columns[position[action.column_name]], action_codes, rows, decoders.get(action.column_name))
        for action, action_codes, rows in zip(categorical_actions, codes, first_rows)
    ]
    return numeric, categorical_results, n_groups
