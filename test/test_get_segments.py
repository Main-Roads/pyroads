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
