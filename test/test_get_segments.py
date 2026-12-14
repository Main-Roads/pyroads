import pandas as pd

from pyroads.reshape import get_segments


def test_pandas_summary_does_not_import_polars(monkeypatch):
    import builtins
    import sys

    original = builtins.__import__

    def check_import(name, *args, **kwargs):
        if name == "polars":
            raise AssertionError("pandas summary imported Polars")
        return original(name, *args, **kwargs)

    data = pd.DataFrame({"road": ["A", "A"], "s": [0.0, 1.0], "e": [1.0, 2.0]})
    monkeypatch.delitem(sys.modules, "polars", raising=False)
    monkeypatch.setattr(builtins, "__import__", check_import)
    result = get_segments(data, id_vars=["road"], start="s", end="e")
    assert result["END_SLK"].tolist() == [2.0]


def test_without_summary_rows_keep_their_segment_id():
    data = pd.DataFrame({
        "road": ["A", "A", "A"],
        "surf": ["S", "S", "T"],
        "s": [0.0, 0.1, 0.2],
        "e": [0.1, 0.2, 0.3],
        "v": [1.0, 2.0, 3.0],
    })
    result = get_segments(data, id_vars=["road"], start="s", end="e", split_at=["surf"], summarise=False)
    assert list(result.columns) == ["road", "SLK", "surf", "v", "segment_id"]
    assert result["SLK"].tolist() == [0.0, 0.1, 0.2]
    assert result["segment_id"].tolist() == [0, 0, 1]


def test_summaries_on_a_one_metre_grid_do_not_stretch(monkeypatch):
    # 1,000 m rows and one 1,001 m row make the grid 1 m; the summary is still
    # computed from the rows, weighted by the metres each covers.
    from pyroads.reshape._functions import get_segments as module

    def no_stretch(*args, **kwargs):
        raise AssertionError("stretched")

    monkeypatch.setattr(module, "stretch", no_stretch)
    lengths = [1.0, 1.0, 1.001]
    start = [0.0, 1.0, 2.0]
    data = pd.DataFrame({"road": ["A"] * 3, "s": start, "e": [a + b for a, b in zip(start, lengths)], "v": [1.0, 2.0, 4.0]})
    result = get_segments(data, id_vars=["road"], start="s", end="e", summarise={"v": ["mean", "size"]})
    assert result[["START_SLK", "END_SLK"]].values.tolist() == [[0.0, 3.001]]
    assert result["v_size"].tolist() == [3001]
    assert result["v_mean"].iloc[0] == pd.Series([1.0] * 1000 + [2.0] * 1000 + [4.0] * 1001).mean()


def _surfaces(surf):
    return pd.DataFrame({
        "road": ["A"] * 5,
        "s": [0.0, 0.1, 0.2, 0.3, 0.4],
        "e": [0.1, 0.2, 0.3, 0.4, 0.5],
        "surf": surf,
    })


def test_missing_text_split_values_form_their_own_segment():
    surf = pd.Series(["S", None, None, "S", "T"], dtype="str" if pd.__version__ >= "3" else object)
    result = get_segments(_surfaces(surf), id_vars=["road"], start="s", end="e", split_at=["surf"])
    assert result[["START_SLK", "END_SLK"]].values.tolist() == [[0.0, 0.1], [0.1, 0.3], [0.3, 0.4], [0.4, 0.5]]
    assert result["surf"].isna().tolist() == [False, True, False, False]


def test_missing_categorical_split_values_form_their_own_segment():
    surf = pd.Categorical(["S", None, None, "S", "T"])
    result = get_segments(_surfaces(surf), id_vars=["road"], start="s", end="e", split_at=["surf"])
    assert len(result) == 4
    assert result["surf"].isna().tolist() == [False, True, False, False]


def test_a_real_minus_one_is_not_a_missing_value():
    result = get_segments(_surfaces([1.0, -1.0, float("nan"), 1.0, 1.0]), id_vars=["road"], start="s", end="e", split_at=["surf"])
    assert result["surf"].tolist()[:2] == [1.0, -1.0]
    assert len(result) == 4


def test_callback_summaries_see_one_value_per_metre_without_stretching(monkeypatch):
    from pyroads.reshape._functions import get_segments as module

    def no_stretch(*args, **kwargs):
        raise AssertionError("stretched")

    def spread(values):
        return float(values.max() - values.min()) + len(values)

    monkeypatch.setattr(module, "stretch", no_stretch)
    data = pd.DataFrame({"road": ["A", "A"], "s": [0.0, 1.0], "e": [1.0, 1.001], "v": [1.0, 4.0]})
    result = get_segments(data, id_vars=["road"], start="s", end="e", summarise={"v": spread})
    assert result["v_spread"].tolist() == [3.0 + 1001]
