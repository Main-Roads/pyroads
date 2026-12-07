"""Save, load and compare golden results across pandas 2 and 3.

Results are stored as Parquet. Text columns read back as ``object`` on
pandas 2 and ``str`` on pandas 3, so comparisons treat every text dtype as
one kind and compare the values, with every missing value as ``None``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_KEY = b"pyroads_golden"


def save(path: Path, result: Any) -> None:
    if isinstance(result, tuple):
        for position, part in enumerate(result):
            save(path.with_name(f"{path.name}__{position}"), part)
        path.with_name(f"{path.name}.tuple").write_text(str(len(result)))
        return
    meta: dict[str, Any] = {"kind": "frame"}
    if isinstance(result, pd.Series):
        meta = {"kind": "series", "name": result.name}
        result = result.to_frame("__value__")
    table = pa.Table.from_pandas(result)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), _KEY: json.dumps(meta).encode()})
    pq.write_table(table, path.with_name(f"{path.name}.parquet"))


def load(path: Path) -> Any:
    count_file = path.with_name(f"{path.name}.tuple")
    if count_file.exists():
        return tuple(load(path.with_name(f"{path.name}__{position}")) for position in range(int(count_file.read_text())))
    table = pq.read_table(path.with_name(f"{path.name}.parquet"))
    meta = json.loads(table.schema.metadata[_KEY])
    frame = table.to_pandas()
    if meta["kind"] == "series":
        return frame["__value__"].rename(meta["name"])
    return frame


def _is_text(values: Any) -> bool:
    dtype = values.dtype
    if isinstance(dtype, pd.StringDtype):
        return True
    if getattr(dtype, "kind", None) == "O":
        return all(isinstance(value, str) or value is None or (isinstance(value, float) and np.isnan(value)) for value in values)
    return False


def _normal(values: Any) -> Any:
    """Text as object with ``None`` for missing; everything else unchanged."""
    if _is_text(values):
        normal = pd.Series(values, copy=True).astype(object)
        normal[pd.isna(normal)] = None
        return normal.to_numpy() if not isinstance(values, pd.Index) else pd.Index(normal.to_numpy(), dtype=object, name=values.name)
    return values


def _assert_index(actual: pd.Index, expected: pd.Index) -> None:
    if isinstance(expected, pd.MultiIndex):
        assert isinstance(actual, pd.MultiIndex)
        assert list(actual.names) == list(expected.names)
        for level in range(expected.nlevels):
            _assert_index(actual.get_level_values(level), expected.get_level_values(level))
        return
    actual, expected = _normal(actual), _normal(expected)
    pd.testing.assert_index_equal(pd.Index(actual), pd.Index(expected), exact="equiv")


def _assert_column(actual: pd.Series, expected: pd.Series, name: Any) -> None:
    if _is_text(expected):
        assert _is_text(actual), f"column {name!r}: expected text, got {actual.dtype}"
        assert list(_normal(actual)) == list(_normal(expected)), f"column {name!r} differs"
        return
    assert actual.dtype == expected.dtype, f"column {name!r}: dtype {actual.dtype} != {expected.dtype}"
    pd.testing.assert_series_equal(
        actual.reset_index(drop=True), expected.reset_index(drop=True), check_names=False, rtol=1e-12, atol=0.0
    )


def assert_same(actual: Any, expected: Any) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for actual_part, expected_part in zip(actual, expected):
            assert_same(actual_part, expected_part)
        return
    if isinstance(expected, pd.Series):
        assert isinstance(actual, pd.Series), type(actual)
        assert actual.name == expected.name
        _assert_index(actual.index, expected.index)
        _assert_column(actual, expected, expected.name)
        return
    assert isinstance(actual, pd.DataFrame), type(actual)
    assert list(actual.columns) == list(expected.columns)
    _assert_index(actual.index, expected.index)
    for name in expected.columns:
        _assert_column(actual[name], expected[name], name)
