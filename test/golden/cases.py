"""Inputs and calls whose pandas results are pinned as golden outputs.

Each case builds small, deterministic pandas inputs (unsorted rows, missing
keys, missing values, gaps and points of equation) and calls one public
function. ``generate.py`` stored the results of pyroads 0.9.1 under
``test/golden/data``; ``test_parity.py`` checks that the current code still
produces them for pandas input, and that Polars input gives the same values
under the rules for frames without an index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Optional

import numpy as np
import pandas as pd

# How a pandas result maps onto the result for Polars input, which has no index:
# "drop": the result has a plain 0..n-1 index, which is discarded;
# "reset": index levels become leading columns;
# "aligned": a Series aligned to the input rows, returned in input row order.
# None: the pandas result refers to input index labels, so only pandas is compared.
PolarsShape = Optional[Literal["drop", "reset", "aligned"]]


@dataclass
class Case:
    name: str
    inputs: Callable[[], Dict[str, pd.DataFrame]]
    call: Callable[..., Any]
    polars: PolarsShape = "drop"


def _network(seed: int, roads: int, rows: int, step: float, *, gaps: bool = True) -> pd.DataFrame:
    frames = []
    for road in range(roads):
        for cwy in ("L", "R"):
            starts = np.arange(rows) * step
            if gaps:
                # Leave a gap half way along every carriageway.
                starts[rows // 2 :] += step / 2
            ends = starts + step
            # The true measure jumps a third of the way along (a point of equation).
            true_offset = np.where(np.arange(rows) >= rows // 3, 50.0, 0.0)
            frames.append(
                pd.DataFrame(
                    {
                        "road": f"H{road:03d}",
                        "cwy": cwy,
                        "slk_from": np.round(starts / 1000, 3),
                        "slk_to": np.round(ends / 1000, 3),
                        "true_from": np.round((starts + true_offset) / 1000, 3),
                        "true_to": np.round((ends + true_offset) / 1000, 3),
                    }
                )
            )
    frame = pd.concat(frames, ignore_index=True)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _with_values(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(frame)
    frame = frame.copy()
    frame["iri"] = np.round(rng.normal(3.0, 1.0, n), 3)
    frame.loc[rng.random(n) < 0.1, "iri"] = np.nan
    frame["rut"] = np.round(rng.normal(8.0, 2.0, n), 2)
    surface = rng.choice(["AC", "SS", "PM"], n).tolist()
    for position in np.flatnonzero(rng.random(n) < 0.1):
        surface[position] = None
    # Default text dtype: ``str`` on pandas 3, ``object`` on pandas 2.
    frame["surface"] = pd.Series(surface, index=frame.index)
    return frame


def _merge_inputs(data_index: str) -> Callable[[], Dict[str, pd.DataFrame]]:
    def build() -> Dict[str, pd.DataFrame]:
        target = _network(1, 3, 8, 100.0)[["road", "cwy", "slk_from", "slk_to"]]
        # A target row with a missing key and one whose road has no data.
        extra = pd.DataFrame({"road": [None, "H999"], "cwy": ["L", "L"], "slk_from": [0.0, 0.0], "slk_to": [0.1, 0.1]})
        target = pd.concat([target, extra], ignore_index=True)
        data = _with_values(_network(2, 3, 30, 30.0), 3).drop(columns=["true_from", "true_to"])
        data.loc[[0, 7], "cwy"] = None
        rng = np.random.default_rng(4)
        if data_index == "int":
            data.index = pd.Index(rng.permutation(len(data)) - len(data) // 2)
        elif data_index == "str":
            data.index = pd.Index([f"r{position:04d}" for position in rng.permutation(len(data))])
        return {"target": target, "data": data}

    return build


def _merge_call(actions: str) -> Callable[..., Any]:
    def call(target: Any, data: Any) -> Any:
        from pyroads.merge import Action, Aggregation, on_slk_intervals

        if actions == "numeric":
            column_actions = [
                Action("iri", Aggregation.LengthWeightedAverage(), "iri_lwa"),
                Action("iri", Aggregation.Average(), "iri_avg"),
                Action("iri", Aggregation.LengthWeightedPercentile(0.75), "iri_p75"),
                Action("rut", Aggregation.Sum(), "rut_sum"),
                Action("rut", Aggregation.SumProportionOfData(), "rut_spd"),
                Action("rut", Aggregation.SumProportionOfTarget(), "rut_spt"),
                Action("rut", Aggregation.Min(), "rut_min"),
                Action("rut", Aggregation.Max(), "rut_max"),
                Action("iri", Aggregation.KeepLongest(), "iri_kl"),
            ]
        elif actions == "labels":
            column_actions = [
                Action("rut", Aggregation.First(), "rut_first"),
                Action("rut", Aggregation.IndexOfMax(), "rut_imax"),
                Action("iri", Aggregation.IndexOfMin(), "iri_imin"),
            ]
        else:
            column_actions = [Action("surface", Aggregation.KeepLongest(), "surface_kl")]
        return on_slk_intervals(target, data, ["road", "cwy"], column_actions, ("slk_from", "slk_to"))

    return call


def _segments_input() -> Dict[str, pd.DataFrame]:
    frame = _with_values(_network(5, 3, 12, 40.0), 6)
    frame.loc[[3, 11], "cwy"] = None
    return {"data": frame}


def _by_measure(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows in measure order within each group, with groups interleaved (the checks need the former)."""
    return frame.sort_values("true_from", kind="stable").reset_index(drop=True)


def _overlay_inputs() -> Dict[str, pd.DataFrame]:
    original = _by_measure(_network(7, 3, 10, 50.0))
    additional = _by_measure(_network(8, 4, 6, 80.0, gaps=False))  # road H003 only exists here
    additional.loc[[2], "cwy"] = None
    return {"original_segmentation": original, "additional_segmentation": additional}


def _lanes_input(index: str) -> Callable[[], Dict[str, pd.DataFrame]]:
    def build() -> Dict[str, pd.DataFrame]:
        lanes = []
        for position, xsp in enumerate(["L1", "L2", "R1"]):
            lane = _network(10 + position, 2, 8 - 2 * position, 60.0, gaps=position == 1)
            lane["xsp"] = xsp
            lanes.append(lane)
        frame = _by_measure(pd.concat(lanes, ignore_index=True).sample(frac=1.0, random_state=3))
        if index == "labels":
            frame.index = pd.Index([f"s{position:03d}" for position in range(len(frame))])
        return {"segmentation": frame}

    return build


def _homogeneous_input(index: str) -> Callable[[], Dict[str, pd.DataFrame]]:
    def build() -> Dict[str, pd.DataFrame]:
        rng = np.random.default_rng(12)
        n = 120
        starts = np.arange(n) * 0.01
        frame = pd.DataFrame(
            {
                "slk_from": np.round(starts, 3),
                "slk_to": np.round(starts + 0.01, 3),
                "a": np.round(np.concatenate([rng.normal(2, 0.2, 40), rng.normal(5, 0.2, 50), rng.normal(3, 0.5, 30)]), 3),
                "b": np.round(rng.normal(10, 1, n), 3),
            }
        )
        frame.loc[[5, 77], "a"] = np.nan
        frame = frame.sample(frac=1.0, random_state=1)
        if index == "range":
            frame = frame.reset_index(drop=True)
        else:
            frame.index = frame.index * 3 + 100
        return {"data": frame}

    return build


def _reshape_input() -> Dict[str, pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "road": ["H001"] * 6 + ["H002"] * 4,
            "s": [0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.0, 0.2, 0.3, 0.5],
            "e": [0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.2, 0.3, 0.5, 0.55],
            "surf": ["A", "A", "B", "B", "B", "A", "C", "C", "C", "C"],
            "v": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, np.nan, 9.0, 10.0],
        }
    )
    return {"data": frame}


def _interval_inputs() -> Dict[str, pd.DataFrame]:
    left = pd.DataFrame({"road": ["H001"] * 4, "s": [0.0, 0.1, 0.2, 0.4], "e": [0.1, 0.2, 0.4, 0.5], "L": list("wxyz")})
    right = pd.DataFrame({"road": ["H001"] * 3, "s": [0.0, 0.15, 0.3], "e": [0.15, 0.3, 0.45], "v": [1.0, np.nan, 3.0]})
    return {"left": left, "right": right}


def _segmenter() -> Any:
    from pyroads import segmenter

    return segmenter


def _homogeneous() -> Any:
    from pyroads import homogeneous_segmentation

    return homogeneous_segmentation


def _reshape() -> Any:
    from pyroads import reshape

    return reshape


def _homogeneous_call(method: str) -> Callable[..., Any]:
    return lambda data: getattr(_homogeneous(), method)(data, ("slk_from", "slk_to"), ["a", "b"], (0.05, 0.3))


def _cross_sections_call(segmentation: Any) -> Any:
    return _segmenter().cross_sections(segmentation, ["road", "cwy"], ["xsp"], ("slk_from", "slk_to"), ("true_from", "true_to"))


CASES = [
    *[
        Case(f"merge_{actions}_{index}", _merge_inputs(index), _merge_call(actions), "drop" if index == "range" else None)
        for actions in ("numeric", "labels", "text")
        for index in ("range", "int", "str")
    ],
    Case(
        "segment_ids_slk",
        _segments_input,
        lambda data: _segmenter().segment_by_categories_and_slk_discontinuities(data, ["road", "cwy"], ("slk_from", "slk_to")),
        "aligned",
    ),
    Case(
        "segment_ids_true",
        _segments_input,
        lambda data: _segmenter().segment_by_categories_and_slk_true_discontinuities(
            data, ["road", "cwy", "surface"], ("slk_from", "slk_to"), ("true_from", "true_to")
        ),
        "aligned",
    ),
    Case(
        "split_rows_by_segmentation",
        _overlay_inputs,
        lambda original_segmentation, additional_segmentation: _segmenter().split_rows_by_segmentation(
            original_segmentation,
            additional_segmentation,
            ["road", "cwy"],
            ("slk_from", "slk_to"),
            ("true_from", "true_to"),
            "original_index",
            "additional_index",
        ),
    ),
    Case("cross_sections_range", _lanes_input("range"), _cross_sections_call),
    Case("cross_sections_labels", _lanes_input("labels"), _cross_sections_call, None),
    Case(
        "cross_sections_normalised",
        _lanes_input("range"),
        lambda segmentation: _segmenter().cross_sections_normalised(
            segmentation, ["road", "cwy"], ["xsp"], ("slk_from", "slk_to"), ("true_from", "true_to")
        ),
    ),
    Case(
        "split_rows_to_max_length",
        lambda: {"data": _segments_input()["data"].dropna(subset=["cwy"]).reset_index(drop=True)},
        lambda data: _segmenter().split_rows_by_category_to_max_segment_length(
            data, ("slk_from", "slk_to"), ("true_from", "true_to"), ["road", "cwy"], 0.1, 0.02
        ),
        "reset",
    ),
    *[
        Case(f"homogeneous_{short}_{index}", _homogeneous_input(index), _homogeneous_call(method), "aligned" if index == "range" else None)
        for short, method in (
            ("mcv", "segment_ids_to_minimize_coefficient_of_variation"),
            ("shs", "segment_ids_to_maximize_spatial_heterogeneity"),
        )
        for index in ("range", "labels")
    ],
    Case("make_segments", _reshape_input, lambda data: _reshape().make_segments(data, start="s", end="e", max_segment=100)),
    Case("stretch", _reshape_input, lambda data: _reshape().stretch(data, start="s", end="e", segment_size=50)),
    Case(
        "get_segments_split_at",
        lambda: {"data": _reshape_input()["data"].drop(columns=["v"])},
        lambda data: _reshape().get_segments(data, id_vars=["road"], start="s", end="e", split_at=True),
    ),
    Case(
        "get_segments_summarise",
        _reshape_input,
        lambda data: _reshape().get_segments(
            data, id_vars=["road"], start="s", end="e", split_at=["surf"], summarise={"v": ["size", "count", "mean", "max"]}
        ),
    ),
    # 0.10.0 fixed interval_merge, which returned one row per grid cell; this
    # golden output was rewritten then, by hand-checked values.
    Case(
        "interval_merge",
        _interval_inputs,
        lambda left, right: _reshape().interval_merge(left, right, id_vars=["road"], start="s", end="e", summarise={"v": "max"}),
    ),
]
