"""Passing pandas and Polars columns to the native code as Arrow tables.

Only the columns an operation needs cross the boundary, and they cross
without copies where the data is already columnar: Polars frames, NumPy
numbers and Arrow-backed pandas strings. Results come back as NumPy arrays or
row positions, and the caller's own library gathers any other columns.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

FrameKind = Literal["pandas", "polars"]


def frame_kind(*frames: Any) -> Optional[FrameKind]:
    """``"pandas"`` or ``"polars"`` if every frame is of that kind, otherwise ``None``."""
    kinds = set()
    for frame in frames:
        if isinstance(frame, pd.DataFrame):
            kinds.add("pandas")
        elif type(frame).__module__.startswith("polars") and type(frame).__name__ == "DataFrame":
            kinds.add("polars")
        else:
            return None
    return kinds.pop() if len(kinds) == 1 else None


def is_text(data_type: pa.DataType) -> bool:
    """Whether an Arrow type holds strings (``string_view`` needs pyarrow 16)."""
    is_view = getattr(pa.types, "is_string_view", None)
    return (
        pa.types.is_string(data_type)
        or pa.types.is_large_string(data_type)
        or (is_view is not None and is_view(data_type))
    )


def _encodable(data_type: pa.DataType) -> bool:
    """Whether the native encoder reads this type directly."""
    if pa.types.is_dictionary(data_type):
        return _encodable(data_type.value_type)
    return (
        is_text(data_type)
        or pa.types.is_integer(data_type)
        or pa.types.is_boolean(data_type)
        or pa.types.is_null(data_type)
        or (pa.types.is_floating(data_type) and not pa.types.is_float16(data_type))
    )


def pandas_arrow(series: Any) -> Optional[Any]:
    """The column as an Arrow array, or ``None`` if Arrow cannot hold it (mixed objects).

    NumPy numbers are wrapped without a copy, and NaN stays a value: the
    native code decides what NaN means for each column.
    """
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        return pa.array(series.to_numpy())
    try:
        return pa.array(series, from_pandas=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
        return None


def masked_codes(codes: np.ndarray) -> pa.Array:
    """int64 codes as an Arrow array with -1 marked missing."""
    codes = np.asarray(codes, dtype=np.int64)
    return pa.array(codes, mask=codes < 0)


def encodable_or_none(array: Optional[Any]) -> Optional[Any]:
    if array is None:
        return None
    return array if _encodable(array.type) else None


def pandas_table(columns: Sequence[Any]) -> pa.Table:
    """A table of already converted columns, named by position."""
    return pa.table({str(position): column for position, column in enumerate(columns)})


def polars_encodable(dtype: Any) -> bool:
    """Whether a Polars column of this type reaches the native encoder as is."""
    import polars as pl

    if dtype in (pl.String, pl.Boolean, pl.Null) or isinstance(dtype, (pl.Categorical, pl.Enum)):
        return True
    return dtype.is_integer() or dtype.is_float()


def polars_table(columns: Sequence[Any]) -> Any:
    """A Polars frame of the given Series, named by position, sharing their buffers."""
    import polars as pl

    return pl.DataFrame([column.alias(str(position)) for position, column in enumerate(columns)])


def gather(series: Any, rows: np.ndarray) -> Any:
    """``series`` at row positions ``rows``, as a column for a new frame.

    Gives the column ``pd.Series(series.to_numpy()[rows]).infer_objects()``
    used to give, without turning Arrow-backed strings into Python objects
    and back.
    """
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and dtype.kind != "O":
        return series.to_numpy()[rows]
    if isinstance(dtype, pd.CategoricalDtype):
        decoded = _decode_categories(series, rows)
        if decoded is not None:
            return decoded
    is_object = isinstance(dtype, np.dtype) and dtype.kind == "O"
    if is_object or (isinstance(dtype, pd.StringDtype) and dtype.na_value is np.nan):
        taken = series.take(rows).reset_index(drop=True)
        return taken.infer_objects() if is_object else taken
    values = series.to_numpy()[rows]
    return pd.Series(values).infer_objects() if values.dtype == object else values


def _decode_categories(series: Any, rows: np.ndarray) -> Optional[Any]:
    """Categories at ``rows`` decoded through Arrow, when they are text that
    pandas keeps as Arrow strings; ``None`` otherwise."""
    categories = series.cat.categories
    target = pd.Series(np.asarray(categories, dtype=object)).infer_objects().dtype
    if not (isinstance(target, pd.StringDtype) and target.storage == "pyarrow"):
        return None
    codes = series.cat.codes.to_numpy()[rows]
    missing = codes < 0
    if len(codes) == 0 or missing.all():
        return None
    values = pc.take(
        pa.array(categories.to_numpy(dtype=object), type=pa.large_string()), pa.array(codes, mask=missing)
    )
    return pd.Series(pd.array(values, dtype=target))
