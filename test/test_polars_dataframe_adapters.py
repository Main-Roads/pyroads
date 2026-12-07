import numpy as np
import pandas as pd
import pytest

from pyroads.mappings.surface import surf_type
from pyroads.reshape import make_segments
from pyroads.segmenter import split_rows_by_category_to_max_segment_length

pl = pytest.importorskip("polars")


def test_segmenter_accepts_and_returns_polars():
    data = pl.DataFrame(
        {
            "road": ["R1"],
            "slk_from": [0.0],
            "slk_to": [10.0],
            "true_from": [0.0],
            "true_to": [10.0],
            "value": [7],
        }
    )

    result = split_rows_by_category_to_max_segment_length(
        data,
        ("slk_from", "slk_to"),
        ("true_from", "true_to"),
        ["road"],
        5.0,
    )

    assert isinstance(result, pl.DataFrame)
    assert result.height == 2


def test_reshape_accepts_and_returns_polars():
    data = pl.DataFrame(
        {"road": ["R1"], "START_SLK": [12.2], "END_SLK": [12.4]}
    )

    result = make_segments(data, start="START_SLK", end="END_SLK", max_segment=100)

    assert isinstance(result, pl.DataFrame)
    assert result.height == 2


def test_mapping_accepts_polars():
    data = pl.DataFrame({"surface_type": [1, 4]})

    result = surf_type(data, source="surface_type", to="short")

    assert isinstance(result, pl.Series)
    assert result.to_list() == ["DGA", "Concrete"]

def test_adapters_match_python_list_conversion():
    import datetime
    import numpy as np
    import pandas as pd
    import pytest

    pl = pytest.importorskip("polars")
    from pyroads._dataframe import _to_pandas, _to_polars

    polars_frame = pl.DataFrame({
        "i64": pl.Series([1, -2, 3], dtype=pl.Int64),
        "i32": pl.Series([1, 2, 3], dtype=pl.Int32),
        "u64": pl.Series([1, 2, 3], dtype=pl.UInt64),
        "f32": pl.Series([0.5, 1.25, 2.0], dtype=pl.Float32),
        "f64": [0.1, float("nan"), 0.3],
        "int_null": pl.Series([1, None, 3], dtype=pl.Int64),
        "float_null": pl.Series([1.5, None, 3.5], dtype=pl.Float64),
        "bool": [True, False, True],
        "bool_null": pl.Series([True, None, False], dtype=pl.Boolean),
        "text": ["a", None, "c"],
        "date": [datetime.date(2024, 1, day) for day in (1, 2, 3)],
    })
    expected = pd.DataFrame(polars_frame.to_dict(as_series=False))
    pd.testing.assert_frame_equal(_to_pandas(polars_frame), expected, check_exact=True)

    pandas_frame = pd.DataFrame({
        "i64": np.array([1, -2, 3]),
        "i32": np.array([1, 2, 3], dtype=np.int32),
        "f32": np.array([0.5, 1.25, 2.0], dtype=np.float32),
        "f64": [0.1, np.nan, 0.3],
        "bool": [True, False, True],
        "nullable": pd.array([1, None, 3], dtype="Int64"),
        "text": ["a", "b", "c"],
    })
    expected_polars = pl.DataFrame(pandas_frame.to_dict(orient="list"))
    result = _to_polars(pandas_frame, pl)
    assert result.schema == expected_polars.schema
    assert result.equals(expected_polars, null_equal=True)
    series = _to_polars(pandas_frame["i32"], pl)
    assert series.dtype == pl.Int64 and series.to_list() == [1, 2, 3]


def test_missing_text_and_categories_return_as_null():
    from pyroads._dataframe import _to_polars

    pandas_frame = pd.DataFrame({
        "text": pd.Series(["a", None, "b"]),
        "object": pd.Series(["a", np.nan, "b"], dtype=object),
        "category": pd.Categorical(["x", None, "y"]),
    })
    result = _to_polars(pandas_frame, pl)
    assert result["text"].to_list() == ["a", None, "b"]
    assert result["object"].to_list() == ["a", None, "b"]
    assert result["category"].to_list() == ["x", None, "y"]
    assert _to_polars(pandas_frame["text"], pl).to_list() == ["a", None, "b"]


def test_mixed_object_columns_still_raise():
    from pyroads._dataframe import _to_polars

    with pytest.raises(TypeError):
        _to_polars(pd.DataFrame({"mixed": pd.Series([1, "x", None], dtype=object)}), pl)
