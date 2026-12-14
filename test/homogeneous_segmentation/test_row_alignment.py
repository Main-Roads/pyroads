"""Segment ids line up with the input rows whatever their order or index."""

import numpy as np
import pandas as pd
import pytest

from pyroads.homogeneous_segmentation import (
    segment_ids_to_maximize_spatial_heterogeneity as shs,
    segment_ids_to_minimize_coefficient_of_variation as mcv,
)

METHODS = [pytest.param(mcv, id="mcv"), pytest.param(shs, id="shs")]


def _data(rows=400):
    rng = np.random.default_rng(4)
    start = np.round(np.arange(rows) * 0.1, 1)
    level = np.repeat([1.0, 5.0, 2.0, 8.0], rows // 4)
    return pd.DataFrame({"from": start, "to": np.round(start + 0.1, 1), "value": level + rng.random(rows)})


@pytest.mark.parametrize("method", METHODS)
def test_unsorted_input_gets_the_same_ids_per_row(method):
    data = _data()
    expected = method(data, ("from", "to"), ["value"], (0.5, 10.0))
    shuffled = data.sample(frac=1, random_state=1)
    result = method(shuffled, ("from", "to"), ["value"], (0.5, 10.0))
    assert result.index.equals(shuffled.index)
    pd.testing.assert_series_equal(result.sort_index(), expected)


@pytest.mark.parametrize("method", METHODS)
def test_rows_with_missing_values_get_na(method):
    data = _data()
    data.loc[[3, 250], "value"] = np.nan
    result = method(data, ("from", "to"), ["value"], (0.5, 10.0))
    assert str(result.dtype) == "Int64"
    assert result.index.equals(data.index)
    assert result.isna().tolist() == data["value"].isna().tolist()
    expected = method(data.dropna(), ("from", "to"), ["value"], (0.5, 10.0))
    assert result.dropna().astype("int64").tolist() == expected.tolist()


@pytest.mark.parametrize("method", METHODS)
def test_single_segment_keeps_the_input_index(method):
    data = _data(8).set_axis(list("abcdefgh"))
    result = method(data, ("from", "to"), ["value"], (0.1, 100.0))
    assert result.index.equals(data.index)
    assert result.tolist() == [1] * 8


@pytest.mark.parametrize("method", METHODS)
def test_automatic_limits_preserve_missing_rows_and_tied_starts(method):
    data = _data(8).sample(frac=1, random_state=2)
    data.loc[1, "value"] = np.nan
    data.loc[2, "from"] = data.loc[3, "from"]
    ids = method(data, ("from", "to"), ["value"], None)
    assert ids.index.equals(data.index)
    assert ids.isna().equals(data["value"].isna())
    assert ids.dropna().tolist() == [1] * 7


@pytest.mark.parametrize("method", METHODS)
def test_row_longer_than_maximum_does_not_loop_forever(method):
    data = pd.DataFrame({"from": [0.0, 0.1, 0.2, 10.2], "to": [0.1, 0.2, 10.2, 10.3], "value": [1.0, 2.0, 3.0, 4.0]})
    result = method(data, ("from", "to"), ["value"], (0.05, 1.0))
    assert len(result) == 4
    assert result.is_monotonic_increasing


@pytest.mark.parametrize("method", METHODS)
def test_polars_input_with_missing_values_returns_nulls(method):
    pl = pytest.importorskip("polars")
    data = pl.DataFrame({"from": [0.0, 10, 20, 30, 40, 50], "to": [10.0, 20, 30, 40, 50, 60], "value": [1.0, None, 3, 4, 5, 6]})
    result = method(data, ("from", "to"), ["value"], (10, 30))
    assert isinstance(result, pl.Series)
    assert result.null_count() == 1 and result[1] is None
