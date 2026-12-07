import pandas as pd
import pytest

from pyroads.merge import merge
from pyroads.merge.exceptions import InvalidAggregationError


def _string_value_frames(kind):
    target = pd.DataFrame(
        [["R1", 0.0, 10.0]],
        columns=["road", "slk_from", "slk_to"],
    )
    data = pd.DataFrame(
        [["R1", 0.0, 10.0, "x"], ["R1", 0.0, 10.0, "y"]],
        columns=["road", "slk_from", "slk_to", "label"],
    )
    if kind == "polars":
        pl = pytest.importorskip("polars")
        return pl.from_pandas(target), pl.from_pandas(data)
    return target, data


@pytest.mark.parametrize(
    ("aggregation_factory", "aggregation_name"),
    [
        (merge.Aggregation.Sum, "Sum"),
        (merge.Aggregation.Average, "Average"),
    ],
)
@pytest.mark.parametrize("kind", ["pandas", "polars"])
def test_non_numeric_aggregations_are_rejected(aggregation_factory, aggregation_name, kind):
    target, data = _string_value_frames(kind)

    with pytest.raises(
        InvalidAggregationError,
        match=(
            f"Aggregation '{aggregation_name}' requires numeric data in column 'label'"
        ),
    ):
        merge.on_slk_intervals(
            target=target,
            data=data,
            join_left=["road"],
            column_actions=[
                merge.Action(
                    "label",
                    aggregation=aggregation_factory(),
                    rename="label_result",
                )
            ],
            from_to=("slk_from", "slk_to"),
        )


@pytest.mark.parametrize("n_jobs", [0, -1, 1.5, True])
def test_n_jobs_must_be_a_positive_integer(n_jobs):
    target, data = _string_value_frames("pandas")
    with pytest.raises(ValueError, match="n_jobs"):
        merge.on_slk_intervals(
            target, data, ["road"], [merge.Action("label", merge.Aggregation.KeepLongest())], ("slk_from", "slk_to"), n_jobs=n_jobs
        )


@pytest.mark.parametrize("kind", ["pandas", "polars"])
def test_n_jobs_gives_the_same_result(kind):
    target, data = _string_value_frames(kind)
    actions = [merge.Action("label", merge.Aggregation.KeepLongest(), rename="kept")]
    default = merge.on_slk_intervals(target, data, ["road"], actions, ("slk_from", "slk_to"))
    single = merge.on_slk_intervals(target, data, ["road"], actions, ("slk_from", "slk_to"), n_jobs=1)
    assert list(default["kept"]) == list(single["kept"]) == ["x"]


def test_mixed_frame_types_are_rejected():
    pl = pytest.importorskip("polars")
    target, data = _string_value_frames("pandas")
    with pytest.raises(TypeError, match="same DataFrame type"):
        merge.on_slk_intervals(
            target, pl.from_pandas(data), ["road"], [merge.Action("label", merge.Aggregation.KeepLongest())], ("slk_from", "slk_to")
        )
