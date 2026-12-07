"""Public results must match the golden outputs of pyroads 0.9.1.

pandas input must reproduce them exactly. Polars input has no index, so its
results are compared after mapping the pandas result through the rules for
frames without an index: row positions instead of labels, index levels as
leading columns, and ids in input row order.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from .cases import CASES, Case
from .store import assert_same, load

pl = pytest.importorskip("polars")

GOLDEN = Path(__file__).with_name("data")

# Polars results whose missing values are still NaN instead of null (D9).
NAN_FOR_MISSING = {
    "merge_numeric_range",
    "merge_labels_range",
    "split_rows_by_segmentation",
    "split_rows_to_max_length",
    "make_segments",
    "stretch",
    "interval_merge",
}
# Polars results that are wrong today, not just differently encoded.
KNOWN_WRONG = {
    "segment_ids_slk": "ids come back in sorted order, not input row order",
    "segment_ids_true": "ids come back in sorted order, not input row order",
    "split_rows_to_max_length": "text columns with missing values fail to convert back to Polars",
}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_pandas_matches_golden(case: Case) -> None:
    assert_same(case.call(**case.inputs()), load(GOLDEN / case.name))


def _expected_polars(result: Any, shape: str, inputs: dict[str, pd.DataFrame]) -> Any:
    if isinstance(result, tuple):
        return tuple(_expected_polars(part, shape, inputs) for part in result)
    if shape == "aligned":
        (frame,) = inputs.values()
        return pl.from_pandas(result.reindex(frame.index).reset_index(drop=True)).rename("")
    frame = result.reset_index() if shape == "reset" else result.reset_index(drop=True)
    return pl.from_pandas(frame)


def _cells(values: Any, strict: bool) -> list:
    cells = []
    for value in values.to_list():
        if isinstance(value, float) and math.isnan(value):
            value = math.nan if strict else None
        cells.append(value)
    return cells


def _assert_polars(actual: Any, expected: Any, strict: bool) -> None:
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for actual_part, expected_part in zip(actual, expected):
            _assert_polars(actual_part, expected_part, strict)
        return
    if isinstance(expected, pl.Series):
        assert isinstance(actual, pl.Series), type(actual)
        pairs = [(expected.name, actual, expected)]
    else:
        assert isinstance(actual, pl.DataFrame), type(actual)
        assert actual.columns == expected.columns
        pairs = [(name, actual[name], expected[name]) for name in expected.columns]
    for name, actual_values, expected_values in pairs:
        assert actual_values.dtype == expected_values.dtype, f"{name}: {actual_values.dtype} != {expected_values.dtype}"
        actual_cells, expected_cells = _cells(actual_values, strict), _cells(expected_values, strict)
        assert len(actual_cells) == len(expected_cells), name
        for row, (left, right) in enumerate(zip(actual_cells, expected_cells)):
            if isinstance(right, float) and isinstance(left, float) and not (math.isnan(left) or math.isnan(right)):
                assert left == pytest.approx(right, rel=1e-12, abs=0.0), f"{name}[{row}]"
            else:
                assert (left is right) or left == right or (left != left and right != right), f"{name}[{row}]: {left!r} != {right!r}"


def _polars_cases() -> list:
    return [case for case in CASES if case.polars is not None]


def _run_polars(case: Case) -> tuple[Any, Any]:
    inputs = case.inputs()
    expected = _expected_polars(load(GOLDEN / case.name), case.polars, inputs)
    actual = case.call(**{name: pl.from_pandas(frame) for name, frame in inputs.items()})
    return actual, expected


@pytest.mark.parametrize("case", _polars_cases(), ids=lambda case: case.name)
def test_polars_values_match_golden(case: Case, request: pytest.FixtureRequest) -> None:
    """Values and row order, counting null and NaN as the same missing value."""
    if case.name in KNOWN_WRONG:
        request.applymarker(pytest.mark.xfail(reason=KNOWN_WRONG[case.name], strict=True))
    actual, expected = _run_polars(case)
    _assert_polars(actual, expected, strict=False)


@pytest.mark.parametrize("case", _polars_cases(), ids=lambda case: case.name)
def test_polars_missing_values_are_null(case: Case, request: pytest.FixtureRequest) -> None:
    """Missing results are null, never NaN, for Polars input (D9)."""
    if case.name in KNOWN_WRONG:
        request.applymarker(pytest.mark.xfail(reason=KNOWN_WRONG[case.name], strict=True))
    elif case.name in NAN_FOR_MISSING:
        request.applymarker(pytest.mark.xfail(reason="missing results are NaN until D9", strict=True))
    actual, expected = _run_polars(case)
    _assert_polars(actual, expected, strict=True)
