"""pandas and Polars frames at the edge of the native segmenter calls.

The segmenter works on key and measure columns only. Those cross into the
native code as Arrow tables (without copies where the data is already
columnar); results come back as measures and row positions, and the
caller's own library gathers every other column.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from pyroads import _edge


def kind_of(*frames: Any) -> _edge.FrameKind:
    kind = _edge.frame_kind(*frames)
    if kind is None:
        raise TypeError("Expected pandas DataFrames or Polars DataFrames, not a mix of both or another type.")
    return kind


def column_names(frame: Any) -> List[str]:
    return list(frame.columns)


def select(frame: Any, names: Sequence[str]) -> Any:
    if isinstance(frame, pd.DataFrame):
        return frame[list(names)]
    return frame.select(list(names))


def is_numeric(frame: Any, name: str) -> bool:
    """Whether the column is numeric the way pandas' ``is_numeric_dtype`` sees it."""
    if isinstance(frame, pd.DataFrame):
        return bool(pd.api.types.is_numeric_dtype(frame[name].dtype))
    import polars as pl

    dtype = frame.schema[name]
    return dtype.is_numeric() and not isinstance(dtype, pl.Decimal) or dtype == pl.Boolean


def dtype_of(frame: Any, name: str) -> Any:
    return frame[name].dtype if isinstance(frame, pd.DataFrame) else frame.schema[name]


def value_at(frame: Any, name: str, row: int) -> Any:
    if isinstance(frame, pd.DataFrame):
        value = frame[name].iloc[row]
        return value.item() if isinstance(value, np.generic) else value
    return frame[name][row]


def _text_kind(arrow_or_dtype: Any, kind: str) -> Optional[str]:
    """``"text"``, ``"number"`` or ``None`` (a column of nulls) for an encodable column."""
    if kind == "pandas":
        import pyarrow as pa

        data_type = arrow_or_dtype.value_type if pa.types.is_dictionary(arrow_or_dtype) else arrow_or_dtype
        if pa.types.is_null(data_type):
            return None
        return "text" if _edge.is_text(data_type) else "number"
    import polars as pl

    if arrow_or_dtype == pl.Null:
        return None
    if arrow_or_dtype == pl.String or isinstance(arrow_or_dtype, (pl.Categorical, pl.Enum)):
        return "text"
    return "number"


def _sorted_codes(frames: Sequence[Any], name: str, strict: bool = False) -> np.ndarray:
    """Codes of a column over several frames in pandas' sorted order (-1 for missing).

    Values pandas cannot sort are numbered by first appearance, or raise
    ``TypeError`` with ``strict``.
    """
    values = pd.concat(
        [frame[name] if isinstance(frame, pd.DataFrame) else frame[name].to_pandas() for frame in frames],
        ignore_index=True,
    )
    try:
        codes, _ = pd.factorize(values, sort=True)
    except TypeError:
        if strict:
            raise
        codes, _ = pd.factorize(values)
    return np.asarray(codes, dtype=np.int64)


def key_columns(kind: str, frames: Sequence[Any], names: Sequence[str], strict: bool = False) -> List[List[Any]]:
    """For each frame, its key columns ready for a native table.

    The native encoder numbers keys in sorted order. Columns it cannot read
    (dates, mixed objects, ...) or that hold text in one frame and numbers in
    another are first numbered by pandas' own sorted factorize; with
    ``strict``, values it cannot sort raise ``TypeError``.
    """
    per_frame: List[List[Any]] = [[] for _ in frames]
    for name in names:
        if kind == "pandas":
            arrays = [_edge.encodable_or_none(_edge.pandas_arrow(frame[name])) for frame in frames]
        else:
            # Polars sorts categories by value (and 0.9.1 compared them as
            # text), unlike pandas, which uses the category order.
            arrays = [_polars_key(frame[name]) for frame in frames]
            arrays = [array if _edge.polars_encodable(array.dtype) else None for array in arrays]
        mixed = False
        if len(arrays) > 1:
            kinds = {_text_kind(a.type if kind == "pandas" else a.dtype, kind) for a in arrays if a is not None}
            mixed = len(kinds - {None}) > 1
        if mixed or any(array is None for array in arrays):
            codes = _sorted_codes(frames, name, strict)
            arrays, start = [], 0
            for frame in frames:
                part = _edge.masked_codes(codes[start : start + len(frame)])
                start += len(frame)
                arrays.append(part if kind == "pandas" else _polars_series(part))
        for columns, array in zip(per_frame, arrays):
            columns.append(array)
    return per_frame


def _polars_key(series: Any) -> Any:
    import polars as pl

    if isinstance(series.dtype, (pl.Categorical, pl.Enum)):
        return series.cast(pl.String)
    return series


def _polars_series(array: Any) -> Any:
    import polars as pl

    return pl.Series(array)


def measure_columns(kind: str, frame: Any, names: Sequence[str]) -> List[Any]:
    if kind == "pandas":
        return [_edge.pandas_arrow(frame[name]) for name in names]
    import polars as pl

    columns = []
    for name in names:
        series = frame[name]
        if not (series.dtype.is_integer() or series.dtype.is_float() or series.dtype == pl.Boolean):
            series = series.cast(pl.Float64)
        columns.append(series)
    return columns


def table(kind: str, columns: Sequence[Any]) -> Any:
    return _edge.pandas_table(columns) if kind == "pandas" else _edge.polars_table(columns)


def segmentation_table(kind: str, data: Any, categories: Sequence[str], measures: Sequence[str]) -> Optional[Any]:
    """Prepare one sortable frame, or leave unusual schemas to the pandas path."""
    if not categories:
        return None
    if kind == "pandas":
        columns = [data[name] for name in measures]
        if not all(pd.api.types.is_numeric_dtype(column.dtype) for column in columns):
            return None
        values = [_edge.pandas_arrow(column) for column in columns]
    else:
        if not all(is_numeric(data, name) for name in measures):
            return None
        values = measure_columns(kind, data, measures)
    try:
        keys = key_columns(kind, [data], categories, strict=True)[0]
    except TypeError:
        return None
    return table(kind, [*keys, *values])


def polars_group_rows(rows: np.ndarray, counts: np.ndarray) -> Any:
    """Expand group positions only after converting to the Polars index width."""
    import polars as pl

    positions = pl.Series(rows).cast(pl.get_index_type())
    return pl.Series(np.repeat(positions.to_numpy(), counts))


def gather(frame: Any, name: str, rows: np.ndarray) -> Any:
    """Column ``name`` at row positions ``rows``, for a new frame of the same kind."""
    if isinstance(frame, pd.DataFrame):
        return _edge.gather(frame[name], rows)
    return frame[name].gather(rows)
