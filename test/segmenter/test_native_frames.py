"""Segmenter calls that read pandas and Polars frames natively."""

import pandas as pd
import pytest

from pyroads import segmenter

pl = pytest.importorskip("polars")

MEASURES = (("slk_from", "slk_to"), ("true_from", "true_to"))


def _lanes(road):
    return pd.DataFrame({
        "road": road,
        "xsp": ["L1", "R1", "L1", "R1"],
        "slk_from": [0.0, 0.0, 0.0, 0.5],
        "slk_to": [1.0, 1.0, 1.0, 1.5],
        "true_from": [0.0, 0.0, 0.0, 0.5],
        "true_to": [1.0, 1.0, 1.0, 1.5],
    })


def test_groups_follow_category_order():
    road = pd.Categorical(["B", "B", "A", "A"], categories=["B", "A"])
    result = segmenter.cross_sections(_lanes(road), ["road"], ["xsp"], *MEASURES)
    assert result.groupby("cross_section_number", sort=True)["road"].first().tolist() == ["B", "A", "A", "A"]


def test_categorical_segments_skip_unused_levels_and_keep_missing_rows_separate():
    road = pd.Categorical(["A", None, "B", None], categories=["B", "unused", "A"])
    data = _lanes(road)
    data["slk_from"] = [0.0, 0.0, 0.0, 1.0]
    result = segmenter.segment_by_categories_and_slk_discontinuities(data, ["road"], MEASURES[0])
    assert result.index.tolist() == [2, 0, 1, 3]
    assert result.tolist() == [0, 1, 2, 3]


def test_polars_cross_sections_keep_key_types_and_give_row_positions():
    # Polars categories sort by value, as Polars sorts them (and as 0.9.1 did).
    frame = pl.from_pandas(_lanes(["B", "B", "A", "A"])).with_columns(pl.col("road").cast(pl.Categorical))
    result = segmenter.cross_sections(frame, ["road"], ["xsp"], *MEASURES)
    expected = segmenter.cross_sections(_lanes(["B", "B", "A", "A"]), ["road"], ["xsp"], *MEASURES)
    assert result.schema["road"] == pl.Categorical
    assert result["road"].cast(pl.String).to_list() == expected["road"].tolist()
    assert result["original_index"].to_list() == expected["original_index"].tolist()


def test_empty_polars_split_keeps_column_types():
    frame = pl.from_pandas(_lanes(["A"] * 4).iloc[:0])
    result = segmenter.split_rows_by_segmentation(frame, frame, ["road"], *MEASURES, "a", "b")
    assert result.height == 0
    assert result.schema["road"] == pl.String
    assert result.schema["a"] == pl.Float64


def test_polars_overlay_gathers_keys_from_either_side_in_sorted_order():
    left = pl.from_pandas(_lanes(["B"] * 4).iloc[:1])
    right = pl.from_pandas(_lanes(["A", "C", "C", "C"]).iloc[:2])
    result = segmenter.split_rows_by_segmentation(left, right, ["road"], *MEASURES, "a", "b")
    assert result.select("road", "a", "b").rows() == [("A", None, 0.0), ("B", 0.0, None), ("C", None, 1.0)]
    assert result.schema["a"] == result.schema["b"] == pl.Float64


def test_polars_checks_name_the_failing_group():
    frame = pl.DataFrame({"road": ["A", "B", "B"], "true_from": [0.0, 0.0, 0.5], "true_to": [1.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match=r"not disjoint intervals for the group \['road'\]:B"):
        segmenter.check_linear_index_is_ordered_and_disjoint(frame, ("true_from", "true_to"), ["road"])
