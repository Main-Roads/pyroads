import pandas as pd
import pytest

from pyroads.merge import Action, Aggregation, on_slk_intervals


def test_interval_merge():
    segments = pd.DataFrame(
        [
            ["H001", 0, 100],
            ["H001", 100, 200],
            ["H001", 200, 300],
            ["H001", 300, 400],
        ],
        columns=["road", "slk_from", "slk_to"],
    )
    data = pd.DataFrame(
        [
            ["H001", 50, 140, 1.0, "A"],
            ["H001", 140, 160, 2.0, "B"],
            ["H001", 160, 180, 3.0, "B"],
            ["H001", 180, 220, 4.0, "B"],
            ["H001", 220, 240, 5.0, "C"],
            ["H001", 240, 260, 5.0, "C"],
            ["H001", 260, 280, 6.0, "D"],
            ["H001", 280, 300, 7.0, "E"],
            ["H001", 300, 320, 8.0, "F"],
        ],
        columns=["road", "slk_from", "slk_to", "measure", "category"],
    )

    result = on_slk_intervals(
        target=segments,
        data=data,
        join_left=["road"],
        column_actions=[
            Action("measure", rename="measure longest value", aggregation=Aggregation.KeepLongest()),
            Action("category", rename="category longest value", aggregation=Aggregation.KeepLongest()),
        ],
        from_to=("slk_from", "slk_to"),
    )

    expected = pd.DataFrame(
        [
            ["H001", 0, 100, 1.0, "A"],
            ["H001", 100, 200, 1.0, "B"],
            ["H001", 200, 300, 5.0, "C"],
            ["H001", 300, 400, 8.0, "F"],
        ],
        columns=["road", "slk_from", "slk_to", "measure longest value", "category longest value"],
    )

    pd.testing.assert_frame_equal(result, expected)

def _true_and_slk_frames():
    # Left SLK lengths (150 m, 50 m) differ from its true lengths (100 m).
    left = pd.DataFrame({"road": ["H1", "H1"], "s": [0.0, 0.15], "e": [0.15, 0.2], "ts": [0.0, 0.1], "te": [0.1, 0.2], "L": ["x", "y"]})
    right = pd.DataFrame({"road": ["H1", "H1"], "s": [0.0, 0.1], "e": [0.1, 0.2], "ts": [0.0, 0.1], "te": [0.1, 0.2], "v": [1.0, 2.0]})
    return left, right


def test_interval_merge_uses_slk_and_true_lengths_for_the_common_step(capsys):
    from pyroads.reshape import interval_merge

    left, right = _true_and_slk_frames()
    result = interval_merge(left, right, id_vars=["road"], start="s", end="e", start_true="ts", end_true="te", summarise={"v": "max"})
    # The step used to come from the true lengths only (100 m), so stretch
    # fell back to 50 m on one side and rows failed to join.
    assert "too large" not in capsys.readouterr().out
    # Row x covers 50 m cells at 0, 50 and 100 m, which meet v = 1, 1 and 2.
    assert result.loc[result["L"] == "x", "v_max"].tolist() == [2.0]


def test_interval_merge_column_order_is_stable():
    from pyroads.reshape import interval_merge

    left, right = _true_and_slk_frames()
    result = interval_merge(left, right, id_vars=["road"], start="s", end="e", start_true="ts", end_true="te", summarise={"v": "max"})
    assert list(result.columns) == ["road", "L", "START_SLK", "START_TRUE", "END_SLK", "END_TRUE", "v_max"]


def test_interval_merge_summarises_each_left_row_over_its_length():
    from pyroads.reshape import interval_merge

    left = pd.DataFrame({"road": ["A", "A", "A"], "s": [0.0, 0.3, 0.5], "e": [0.3, 0.5, 0.6], "surf": ["X", "Y", "Y"]})
    right = pd.DataFrame({"road": ["A", "A", "A"], "s": [0.0, 0.1, 0.4], "e": [0.1, 0.4, 0.6], "v": [1.0, 2.0, 3.0]})
    by_row = interval_merge(left, right, id_vars=["road"], start="s", end="e", summarise={"v": ["max", "mean"]})
    assert by_row[["START_SLK", "END_SLK"]].values.tolist() == [[0.0, 0.3], [0.3, 0.5], [0.5, 0.6]]
    assert by_row["v_max"].tolist() == [2.0, 3.0, 3.0]
    assert by_row["v_mean"].tolist() == pytest.approx([5 / 3, 2.5, 3.0])
    # Without the row ranges, touching rows with the same split values merge.
    merged = interval_merge(left, right, id_vars=["road"], start="s", end="e", summarise={"v": "mean"}, use_ranges=False)
    assert merged[["START_SLK", "END_SLK", "surf"]].values.tolist() == [[0.0, 0.3, "X"], [0.3, 0.6, "Y"]]
    assert merged["v_mean"].tolist() == pytest.approx([5 / 3, 8 / 3])


def test_interval_merge_does_not_stretch_rows(monkeypatch):
    from pyroads.reshape import interval_merge
    from pyroads.reshape._functions import interval_merge as module

    def no_stretch(*args, **kwargs):
        raise AssertionError("stretched")

    monkeypatch.setattr(module, "stretch", no_stretch)
    # One 1.001 km row makes the grid 1 m.
    left = pd.DataFrame({"road": ["A", "A"], "s": [0.0, 1.0], "e": [1.0, 2.001]})
    right = pd.DataFrame({"road": ["A"], "s": [0.0], "e": [1.5], "v": [2.0]})
    result = interval_merge(left, right, id_vars=["road"], start="s", end="e", summarise={"v": ["mean", "count", "size"]})
    assert result[["v_mean", "v_count", "v_size"]].values.tolist() == [[2.0, 1000, 1000], [2.0, 500, 1001]]
