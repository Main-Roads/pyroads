import numpy as np
import pandas as pd
import pytest

from pyroads.merge import _native_merge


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
        actual = _native_merge.group_ids("pandas", target, data, keys)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])


def test_group_ids_with_long_runs_match_concat_ngroup():
    target = pd.DataFrame({"road": np.repeat(["B", "A", "C"], [5, 3, 4]), "cwy": "L"})
    data = pd.DataFrame({"road": np.repeat(["A", "D", "B", "A"], [50, 20, 30, 10]), "cwy": "L"})
    data.loc[60:65, "cwy"] = None
    expected = _reference_group_ids(target, data, ["road", "cwy"])
    actual = _native_merge.group_ids("pandas", target, data, ["road", "cwy"])
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize("kind", ["sorted", "unsorted", "nullable", "float"])
@pytest.mark.parametrize("keys", [["road"], ["road", "cwy"], ["road", "cwy", "lane"]])
def test_polars_group_ids_match_dense_rank_groups(kind, keys):
    pl = pytest.importorskip("polars")
    for seed in range(3):
        frames = []
        for rows, offset in ((300, 0), (2000, 10)):
            frame = _frames(kind, rows, seed + offset)
            if kind != "unsorted":
                frame = frame.sort_values(keys, kind="stable", na_position="last")
            frames.append(pl.from_pandas(frame.reset_index(drop=True)))
        target, data = frames
        combined = pl.concat([target.select(keys), data.select(keys)], how="vertical_relaxed")
        missing = combined.select(pl.any_horizontal([pl.col(key).is_null() for key in keys])).to_series().to_numpy()
        rank = combined.select(pl.struct(keys).rank("dense")).to_series().to_numpy().astype(np.int64) - 1
        expected = np.where(missing, -1, rank)
        actual = np.concatenate(_native_merge.group_ids("polars", target, data, keys))
        # Ids are numbered differently, but must split the rows the same way.
        np.testing.assert_array_equal(actual < 0, expected < 0)
        np.testing.assert_array_equal(pd.factorize(actual)[0], pd.factorize(expected)[0])
