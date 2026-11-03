"""The fast merge path handles any data index without falling back to the dense path."""

import numpy as np
import pandas as pd
import pytest

from pyroads.merge import Action, Aggregation, merge, on_slk_intervals


def _frames(index):
    target = pd.DataFrame({"road": ["H1", "H1", "H2"], "from": [0.0, 1.0, 0.0], "to": [1.0, 2.0, 1.0]})
    data = pd.DataFrame(
        {
            "road": ["H1", "H1", "H1", "H2"],
            "from": [0.0, 0.5, 1.0, 0.0],
            "to": [0.5, 1.0, 2.0, 1.0],
            "value": [1.0, 2.0, 3.0, 4.0],
            "category": ["a", "b", "c", None],
        },
        index=index,
    )
    return target, data


ACTIONS = [
    Action("value", rename="first", aggregation=Aggregation.First()),
    Action("value", rename="max", aggregation=Aggregation.Max()),
    Action("value", rename="min", aggregation=Aggregation.Min()),
    Action("value", rename="index_of_max", aggregation=Aggregation.IndexOfMax()),
    Action("value", rename="index_of_min", aggregation=Aggregation.IndexOfMin()),
]


def _never_dense(monkeypatch):
    def fail(**kwargs):
        raise AssertionError("the dense optimized path should not be used")

    monkeypatch.setattr(merge, "on_slk_intervals_optimized", fail)


def test_string_index_uses_fast_path_and_returns_labels(monkeypatch):
    _never_dense(monkeypatch)
    target, data = _frames(["w", "x", "y", "z"])
    result = on_slk_intervals(target, data, ["road"], ACTIONS, ("from", "to"))
    assert result["first"].tolist() == [1.0, 3.0, 4.0]
    assert result["max"].tolist() == [2.0, 3.0, 4.0]
    assert result["index_of_max"].tolist() == ["x", "y", "z"]
    assert result["index_of_min"].tolist() == ["w", "y", "z"]


def test_float_index_labels_are_not_truncated(monkeypatch):
    _never_dense(monkeypatch)
    target, data = _frames([10.5, 20.7, 3.25, 7.0])
    result = on_slk_intervals(target, data, ["road"], ACTIONS, ("from", "to"))
    assert result["index_of_max"].tolist() == [20.7, 3.25, 7.0]
    assert result["index_of_min"].tolist() == [10.5, 3.25, 7.0]
    # First keeps the smallest-label semantics of numeric indexes.
    assert result["first"].tolist() == [1.0, 3.0, 4.0]


def test_negative_index_does_not_hide_max_and_min(monkeypatch):
    _never_dense(monkeypatch)
    target, data = _frames([-1, -2, -3, -4])
    result = on_slk_intervals(target, data, ["road"], ACTIONS, ("from", "to"))
    assert result["max"].tolist() == [2.0, 3.0, 4.0]
    assert result["min"].tolist() == [1.0, 3.0, 4.0]
    assert result["index_of_max"].tolist() == [-2.0, -3.0, -4.0]
    # The smallest label overlapping the first target is -2.
    assert result["first"].tolist() == [2.0, 3.0, 4.0]


def test_index_of_max_is_nan_without_overlap():
    target, data = _frames(["w", "x", "y", "z"])
    target.loc[3] = ["H3", 0.0, 1.0]
    result = on_slk_intervals(target, data, ["road"], ACTIONS, ("from", "to"))
    assert pd.isna(result["index_of_max"].iloc[3])


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_deprecated_keep_longest_segment_on_strings_uses_fast_path(monkeypatch):
    _never_dense(monkeypatch)
    target, data = _frames(None)
    actions = [Action("category", rename="segment", aggregation=Aggregation.KeepLongestSegment())]
    result = on_slk_intervals(target, data, ["road"], actions, ("from", "to"))
    assert result["segment"].iloc[0] in {"a", "b"}
    assert result["segment"].iloc[1] == "c"
    assert pd.isna(result["segment"].iloc[2])


def test_string_index_matches_range_index():
    rng = np.random.default_rng(3)
    starts = np.round(np.sort(rng.choice(np.arange(0, 10, 0.01), 400, replace=False)), 2)
    data = pd.DataFrame({"road": "H1", "from": starts, "to": np.round(starts + 0.05, 2), "value": rng.random(400)})
    target = pd.DataFrame({"road": "H1", "from": np.arange(0, 10, 0.5), "to": np.arange(0.5, 10.5, 0.5)})
    actions = [
        Action("value", rename="lwa", aggregation=Aggregation.LengthWeightedAverage()),
        Action("value", rename="first", aggregation=Aggregation.First()),
        Action("value", rename="index_of_max", aggregation=Aggregation.IndexOfMax()),
    ]
    plain = on_slk_intervals(target, data, ["road"], actions, ("from", "to"))
    labelled = on_slk_intervals(target, data.set_axis([f"r{i}" for i in range(len(data))]), ["road"], actions, ("from", "to"))
    pd.testing.assert_series_equal(labelled["lwa"], plain["lwa"])
    pd.testing.assert_series_equal(labelled["first"], plain["first"])
    assert labelled["index_of_max"].tolist() == [f"r{int(i)}" for i in plain["index_of_max"]]
