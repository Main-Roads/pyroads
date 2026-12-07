"""Small adapters shared by pandas- and Polars-facing public APIs."""

from __future__ import annotations

from functools import wraps
import inspect
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd


def _polars_module() -> Any:
    try:
        import polars as pl
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "polars is required when a Polars DataFrame is passed. "
            "Install with: pip install pyroads[polars]"
        ) from error
    return pl


def _is_polars_dataframe(value: Any) -> bool:
    try:
        pl = _polars_module()
    except ImportError:
        return False
    return isinstance(value, pl.DataFrame)


def _polars_column_to_pandas(series: Any, pl: Any) -> Any:
    """Column values giving the same pandas column as ``series.to_list()``.

    Numeric, boolean and text columns skip the Python list; other types use it.
    """
    dtype = series.dtype
    if (dtype.is_integer() and dtype != pl.UInt64) or dtype.is_float():
        values = series.to_numpy()
        if dtype.is_integer() and series.null_count() == 0:
            return values.astype(np.int64, copy=False)
        # Integer columns with nulls become float64 with NaN, as from a list.
        return values.astype(np.float64, copy=False)
    if dtype == pl.Boolean and series.null_count() == 0:
        return series.to_numpy()
    if dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum)):
        text = series.cast(pl.String)
        if getattr(pd.options.future, "infer_string", False):
            # pandas 3 keeps text as Arrow, so the buffers carry over as they are.
            return pd.array(text.to_arrow(), dtype="str")
        return text.to_numpy()
    return series.to_list()


def _pandas_numpy_column(series: pd.Series) -> Any:
    """Integer, float and boolean NumPy columns as arrays; unsigned integers keep their width."""
    dtype = series.dtype
    if isinstance(dtype, np.dtype):
        if dtype.kind == "i":
            return series.to_numpy().astype(np.int64, copy=False)
        if dtype.kind == "u":
            return series.to_numpy()
        if dtype.kind == "f":
            return series.to_numpy().astype(np.float64, copy=False)
        if dtype.kind == "b":
            return series.to_numpy()
    return None


def _column_to_polars(name: Any, series: pd.Series, pl: Any) -> Any:
    """Convert one pandas column through Arrow, so missing values become null.

    Columns Arrow cannot represent (such as mixed-type objects) keep the
    Python list conversion and its errors.
    """
    import pyarrow as pa

    try:
        return pl.Series(name, pa.array(series, from_pandas=True))
    except (ValueError, TypeError):
        values = [None if item is pd.NA else item for item in series.tolist()]
        return pl.Series(name, values)


def _to_pandas(value: Any) -> Any:
    if _is_polars_dataframe(value):
        pl = _polars_module()
        return pd.DataFrame({name: _polars_column_to_pandas(value[name], pl) for name in value.columns})
    if isinstance(value, tuple):
        return tuple(_to_pandas(item) for item in value)
    if isinstance(value, list):
        return [_to_pandas(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_pandas(item) for key, item in value.items()}
    return value


def _to_polars(value: Any, pl: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        frame = value.reset_index() if isinstance(value.index, pd.MultiIndex) else value
        if not frame.columns.is_unique:
            return pl.DataFrame(frame.to_dict(orient="list"))
        columns = []
        for name, column in frame.items():
            values = _pandas_numpy_column(column)
            columns.append(pl.Series(name, values) if values is not None else _column_to_polars(name, column, pl))
        return pl.DataFrame(columns)
    if isinstance(value, pd.Series):
        values = _pandas_numpy_column(value)
        if values is not None:
            return pl.Series(values)
        return _column_to_polars("", value, pl)
    if isinstance(value, tuple):
        return tuple(_to_polars(item, pl) for item in value)
    if isinstance(value, list):
        return [_to_polars(item, pl) for item in value]
    if isinstance(value, dict):
        return {key: _to_polars(item, pl) for key, item in value.items()}
    return value


def supports_pandas_and_polars(
    function: Callable[..., Any], *, rows_of: Optional[str] = None
) -> Callable[..., Any]:
    """Allow a public pandas implementation to accept eager Polars frames.

    ``rows_of`` names the argument whose rows a Series result describes. The
    pandas implementation may return such a Series in another order, aligned
    by index; Polars frames have no index, so the result is put back in the
    argument's row order before conversion.
    """
    signature = inspect.signature(function) if rows_of else None

    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        values = (*args, *kwargs.values())
        uses_polars = any(_is_polars_dataframe(value) for value in values)
        if not uses_polars:
            return function(*args, **kwargs)

        pl = _polars_module()
        pandas_args = [_to_pandas(value) for value in args]
        pandas_kwargs = {key: _to_pandas(value) for key, value in kwargs.items()}
        result = function(*pandas_args, **pandas_kwargs)
        if signature is not None and rows_of is not None and isinstance(result, pd.Series):
            frame = signature.bind(*pandas_args, **pandas_kwargs).arguments[rows_of]
            result = result.reindex(frame.index)
        return _to_polars(result, pl)

    return wrapper
