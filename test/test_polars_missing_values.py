"""Polars results mark missing values null and keep NaN that is a real value (D9)."""

import math

import pytest

from pyroads import reshape, segmenter

pl = pytest.importorskip("polars")

def _max_length_split(values):
    data = pl.DataFrame({
        "road": ["A"] * 3,
        "slk_from": [0.0, 1.0, 2.0],
        "slk_to": [1.0, 2.0, 3.0],
        "true_from": [0.0, 1.0, 2.0],
        "true_to": [1.0, 2.0, 3.0],
        "v": values,
    }, schema_overrides={"v": pl.Float64})
    return segmenter.split_rows_by_category_to_max_segment_length(
        data, ("slk_from", "slk_to"), ("true_from", "true_to"), ["road"], 1
    )["v"]


def test_carried_values_keep_null():
    result = _max_length_split([None, 4.0, 5.0])
    assert result.is_null().to_list() == [True, False, False]


def test_carried_values_keep_nan():
    result = _max_length_split([float("nan"), 4.0, 5.0])
    assert result.null_count() == 0
    assert math.isnan(result[0])


def test_carried_values_keep_null_and_nan_together():
    result = _max_length_split([None, float("nan"), 5.0])
    assert result.is_null().to_list() == [True, False, False]
    assert math.isnan(result[1])


def test_overlay_positions_are_null_when_one_side_has_no_row():
    original = pl.DataFrame({"road": ["A"], "slk_from": [0.0], "slk_to": [1.0], "true_from": [0.0], "true_to": [1.0]})
    additional = pl.DataFrame({"road": ["A"], "slk_from": [0.5], "slk_to": [2.0], "true_from": [0.5], "true_to": [2.0]})
    result = segmenter.split_rows_by_segmentation(
        original, additional, ["road"], ("slk_from", "slk_to"), ("true_from", "true_to"), "a", "b"
    )
    assert result["a"].is_null().to_list() == [False, False, True]
    assert result["b"].is_null().to_list() == [True, False, False]
    assert result["a"].is_nan().sum() == 0


def test_summary_without_valid_values_is_null_and_arithmetic_nan_stays():
    data = pl.DataFrame({
        "road": ["A", "A", "B", "B", "C", "C"],
        "s": [0.0, 1.0] * 3,
        "e": [1.0, 2.0] * 3,
        "v": [math.inf, -math.inf, None, None, 2.0, 6.0],
    })
    result = reshape.get_segments(data, id_vars=["road"], start="s", end="e", summarise={"v": "mean"})["v_mean"]
    assert math.isnan(result[0])
    assert result[1] is None
    assert result[2] == 4.0


def test_interval_merge_summary_without_matches_is_null():
    left = pl.DataFrame({"road": ["A"] * 3, "s": [0.0, 1.0, 2.0], "e": [1.0, 2.0, 3.0]})
    right = pl.DataFrame({"road": ["A"], "s": [0.0], "e": [1.0], "v": [5.0]})
    result = reshape.interval_merge(left, right, id_vars=["road"], start="s", end="e", summarise={"v": "max"})
    assert result["v_max"].to_list() == [5.0, None, None]


def test_summary_callback_returning_none_is_null():
    data = pl.DataFrame({"road": ["A", "B", "C"], "s": [0.0] * 3, "e": [1.0] * 3, "v": [1.0, 4.0, float("nan")]})

    def odd(values):
        return None if values.iloc[0] == 1.0 else values.iloc[0]

    result = reshape.get_segments(data, id_vars=["road"], start="s", end="e", summarise={"v": odd})["v_odd"]
    assert result[0] is None
    assert result[1] == 4.0
    assert math.isnan(result[2])
