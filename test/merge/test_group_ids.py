import numpy as np
import pandas as pd
import pytest

from pyroads.merge import _grouped


def _reference_group_ids(target, data, join_left):
    keys = pd.concat([target[join_left], data[join_left]], ignore_index=True)
    ids = keys.groupby(join_left, sort=False, dropna=True).ngroup().fillna(-1).to_numpy(dtype=np.int64)
    return ids[: len(target)], ids[len(target):]


def _frames(kind, rows, seed):
    rng = np.random.default_rng(seed)
    road = rng.choice(["H1", "H2", "M3", None], rows)
    cwy = rng.choice(["L", "R", "S"], rows)
    if kind == "sorted":
        order = np.lexsort([cwy, road.astype(str)])
        road, cwy = road[order], cwy[order]
    frame = pd.DataFrame({"road": road, "cwy": cwy, "lane": rng.integers(0, 3, rows)})
    if kind == "category":
        frame["road"] = frame["road"].astype("category")
    if kind == "nullable":
        frame["lane"] = pd.array(np.where(rng.random(rows) < 0.1, None, frame["lane"]), dtype="Int64")
        frame["cwy"] = frame["cwy"].astype("string")
        frame.loc[::17, "cwy"] = pd.NA
    if kind == "float":
        frame["lane"] = np.where(rng.random(rows) < 0.1, np.nan, frame["lane"].astype(float))
    return frame


@pytest.mark.parametrize("kind", ["sorted", "unsorted", "category", "nullable", "float"])
@pytest.mark.parametrize("keys", [["road"], ["road", "cwy"], ["road", "cwy", "lane"]])
def test_group_ids_match_concat_ngroup(kind, keys):
    for seed in range(3):
        target = _frames(kind, 300, seed)
        data = _frames(kind, 2000, seed + 10)
        if kind != "unsorted":
            target = target.sort_values(keys, kind="stable", na_position="last").reset_index(drop=True)
            data = data.sort_values(keys, kind="stable", na_position="last").reset_index(drop=True)
        expected = _reference_group_ids(target, data, keys)
        actual = _grouped.pandas_group_ids(target, data, keys)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])


def test_group_ids_with_long_runs_match_concat_ngroup():
    target = pd.DataFrame({"road": np.repeat(["B", "A", "C"], [5, 3, 4]), "cwy": "L"})
    data = pd.DataFrame({"road": np.repeat(["A", "D", "B", "A"], [50, 20, 30, 10]), "cwy": "L"})
    data.loc[60:65, "cwy"] = None
    expected = _reference_group_ids(target, data, ["road", "cwy"])
    actual = _grouped.pandas_group_ids(target, data, ["road", "cwy"])
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
