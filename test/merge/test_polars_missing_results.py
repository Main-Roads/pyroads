"""For Polars input, a result with nothing to aggregate is null, never NaN."""

import math

import pytest

from pyroads.merge import Action, Aggregation, on_slk_intervals

pl = pytest.importorskip("polars")

FROM_TO = ("slk_from", "slk_to")


def _merge(data_values, actions):
    target = pl.DataFrame({
        "road": ["A", "A", "B"],
        "slk_from": [0.0, 1.0, 0.0],
        "slk_to": [1.0, 2.0, 1.0],
        "kept": [float("nan"), 1.0, 2.0],
    })
    data = pl.DataFrame({
        "road": ["A", "A", "A"],
        "slk_from": [0.0, 0.0, 1.0],
        "slk_to": [1.0, 1.0, 2.0],
        "v": data_values,
    }, schema_overrides={"v": pl.Float64})
    return on_slk_intervals(target, data, ["road"], actions, FROM_TO)


@pytest.mark.parametrize("aggregation", [
    Aggregation.Max(), Aggregation.Sum(), Aggregation.LengthWeightedAverage(), Aggregation.First(),
    Aggregation.IndexOfMin(), Aggregation.LengthWeightedPercentile(0.5), Aggregation.KeepLongest(),
])
def test_no_overlap_and_only_missing_values_give_null(aggregation):
    result = _merge([1.0, 2.0, None], [Action("v", aggregation, "out")])
    # Row 1 overlaps only a missing value; row 2 has no data at all.
    assert result["out"].is_null().to_list() == [False, True, True]
    assert not result["out"].is_nan().any()


def test_nan_from_arithmetic_stays_nan():
    result = _merge([float("inf"), float("-inf"), 1.0], [Action("v", Aggregation.LengthWeightedAverage(), "out")])
    first = result["out"][0]
    assert first is not None and math.isnan(first)
    assert result["out"].is_null().to_list() == [False, False, True]


def test_target_columns_keep_their_values():
    result = _merge([1.0, 2.0, 3.0], [Action("v", Aggregation.Max(), "out")])
    assert result["kept"].is_nan().to_list() == [True, False, False]
    assert result["kept"].null_count() == 0


def test_pandas_results_stay_nan():
    result = _merge([1.0, 2.0, None], [Action("v", Aggregation.Max(), "out")])
    pandas_result = on_slk_intervals(
        pl.DataFrame({"road": ["A"], "slk_from": [5.0], "slk_to": [6.0]}).to_pandas(),
        pl.DataFrame({"road": ["A"], "slk_from": [0.0], "slk_to": [1.0], "v": [1.0]}).to_pandas(),
        ["road"], [Action("v", Aggregation.Max(), "out")], FROM_TO,
    )
    assert math.isnan(pandas_result["out"].iloc[0])
    assert result["out"].dtype == pl.Float64
