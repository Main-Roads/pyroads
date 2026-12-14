import pandas as pd

from pyroads.reshape import get_segments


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
