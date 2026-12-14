import os

import pandas as pd
import pytest

import pyroads
from pyroads import reshape, segmenter


@pytest.fixture(autouse=True)
def restore_threads():
    yield
    pyroads.set_num_threads(None)


def test_set_num_threads_sets_the_default():
    pyroads.set_num_threads(2)
    assert pyroads.get_num_threads() == 2
    pyroads.set_num_threads(None)
    assert pyroads.get_num_threads() == int(os.environ.get("RAYON_NUM_THREADS", 0) or os.cpu_count())


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_thread_counts_must_be_positive_integers(value):
    with pytest.raises(ValueError, match="positive integer"):
        pyroads.set_num_threads(value)
    with pytest.raises(ValueError, match="n_jobs"):
        segmenter.segment_by_categories_and_slk_discontinuities(
            pd.DataFrame({"road": ["A"], "s": [0.0], "e": [1.0]}), ["road"], ("s", "e"), n_jobs=value
        )


def test_results_do_not_depend_on_the_thread_count():
    data = pd.DataFrame({
        "road": ["A", "B"] * 3000,
        "s": [float(i // 2) for i in range(6000)],
        "e": [float(i // 2 + 1) for i in range(6000)],
    })
    data.loc[1000, "s"] = 499.5
    pyroads.set_num_threads(1)
    one = segmenter.segment_by_categories_and_slk_discontinuities(data, ["road"], ("s", "e"))
    pyroads.set_num_threads(None)
    many = segmenter.segment_by_categories_and_slk_discontinuities(data, ["road"], ("s", "e"), n_jobs=4)
    pd.testing.assert_series_equal(one, many)


def test_reshape_thread_override_is_local():
    pyroads.set_num_threads(2)
    left = pd.DataFrame({"road": ["A"], "s": [0.0], "e": [2.0]})
    right = pd.DataFrame({"road": ["A", "A"], "s": [0.0, 1.0], "e": [1.0, 2.0], "v": [1.0, 3.0]})
    for function, args in [(reshape.get_segments, (right,)), (reshape.interval_merge, (left, right))]:
        with pytest.raises(ValueError, match="n_jobs"):
            function(*args, id_vars=["road"], start="s", end="e", n_jobs=0)
        result = function(*args, id_vars=["road"], start="s", end="e", summarise={"v": "mean"}, n_jobs=1)
        assert result["v_mean"].tolist() == [2.0]
        assert pyroads.get_num_threads() == 2
