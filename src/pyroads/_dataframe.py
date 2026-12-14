"""Small adapters shared by pandas- and Polars-facing public APIs."""

from __future__ import annotations

from functools import wraps
import inspect
import sys
from typing import Any, Callable, Dict, Iterable, Optional, Set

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
    # A real Polars frame (including a subclass) already has Polars loaded.
    return isinstance(value, getattr(sys.modules.get("polars"), "DataFrame", ()))


def _infers_string() -> bool:
    """Whether pandas stores text as Arrow strings (pandas 3, or the 2.x option)."""
    if int(pd.__version__.split(".")[0]) >= 3:
        return isinstance(pd.api.types.pandas_dtype("str"), pd.StringDtype)
    try:
        return bool(pd.get_option("future.infer_string"))
    except (KeyError, AttributeError):  # pandas before 2.1 has no such option
        return False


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
        if _infers_string():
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


Columns = Callable[[Dict[str, Any]], Iterable[Any]]


def _names(columns: Optional[Columns], arguments: Dict[str, Any]) -> Set[Any]:
    if columns is None:
        return set()
    return {name for name in columns(arguments) if name is not None}


def _nan_to_null(result: Any, inputs: Iterable[Any], missing: Set[Any], computed: Set[Any], pl: Any) -> Any:
    """Mark missing values of a Polars result null, keeping NaN that is a real value.

    ``missing`` columns use NaN only to mean "no value". Any other float column
    named like a column of a Polars input was carried over from it; when that
    input held no NaN, every NaN in the result came from a null or from a row
    with no source, so it becomes null too. ``computed`` columns, and inputs
    that held NaN, are left as they are.
    """
    if not isinstance(result, pl.DataFrame):
        return result
    carried = {}
    for frame in inputs:
        for name in frame.columns:
            if frame.schema[name].is_float() and name not in computed:
                carried[name] = carried.get(name, True) and not bool(frame[name].is_nan().any())
    columns = [
        name
        for name in result.columns
        if result.schema[name].is_float() and (name in missing or carried.get(name, False))
    ]
    if not columns:
        return result
    return result.with_columns(pl.col(columns).fill_nan(None))


def supports_pandas_and_polars(
    function: Callable[..., Any],
    *,
    rows_of: Optional[str] = None,
    missing: Optional[Columns] = None,
    computed: Optional[Columns] = None,
) -> Callable[..., Any]:
    """Allow a public pandas implementation to accept eager Polars frames.

    ``rows_of`` names the argument whose rows a Series result describes. The
    pandas implementation may return such a Series in another order, aligned
    by index; Polars frames have no index, so the result is put back in the
    argument's row order before conversion.

    ``missing`` and ``computed`` take the bound arguments and name result
    columns: ``missing`` ones use NaN only for "no value", and ``computed``
    ones (such as recalculated measures) may hold NaN from arithmetic. With
    either given, missing float values of a Polars result become null (see
    :func:`_nan_to_null`).
    """
    signature = inspect.signature(function)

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
        if rows_of is not None and isinstance(result, pd.Series):
            frame = signature.bind(*pandas_args, **pandas_kwargs).arguments[rows_of]
            result = result.reindex(frame.index)
        result = _to_polars(result, pl)
        if missing is None and computed is None:
            return result
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        inputs = [value for value in values if _is_polars_dataframe(value)]
        return _nan_to_null(result, inputs, _names(missing, arguments), _names(computed, arguments), pl)

    return wrapper
