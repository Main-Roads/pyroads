from typing import Any, List, Sequence, Tuple

import pandas as pd

from pyroads._backend import native
from . import _native_frames as frames

# Modes of `native.check_measure`.
_LINEAR, _ORDERED, _MONOTONIC = 0, 1, 2


def _group_label(df, categories: List[str], row: int):
    values = [frames.value_at(df, category, row) for category in categories]
    return values[0] if len(categories) == 1 else tuple(values)


def _check_measure(df, categories: Sequence[str], measure: Sequence[str], mode: int):
    kind = frames.kind_of(df)
    keys = frames.key_columns(kind, [df], categories)[0] if categories else []
    table = frames.table(kind, [*keys, *frames.measure_columns(kind, df, measure)])
    return native.check_measure(table, len(keys), mode)


def raise_linear_index_failure(code: int, measure: Sequence[str]) -> None:
    """Raise the `check_linear_index` error for a native failure code."""
    column_names = ", ".join(measure)
    if code == 1:
        raise ValueError(f"The columns ({column_names}) contain at least one NaN value")
    if code == 2:
        raise ValueError(
            f"The columns ({column_names}) contain at least one row where the first column is greater than the second"
        )
    raise ValueError(f"The columns ({column_names}) contain at least one zero length segment")


def raise_ordered_failure(check: int, df, measure: Tuple[str, str], categories: List[str], row: int) -> None:
    """Raise the `check_linear_index_is_ordered_and_disjoint` error for a native failure."""
    group_index = _group_label(df, categories, row)
    if check == 0:
        raise ValueError(
            f"The column {measure[0]} is not monotonic increasing for the group {categories}:{group_index}. Please try sorting your dataset by {measure[0]}. Otherwise remove overlapping segments."
        )
    if check == 1:
        raise ValueError(
            f"The column {measure[1]} is not monotonic increasing for the group {categories}:{group_index}. Please try sorting your dataset by {measure[0]}. Otherwise remove overlapping segments."
        )
    raise ValueError(
        f"The columns {measure} have rows which are not disjoint intervals for the group {categories}:{group_index}."
    )


def measures_are_numeric(df, *measures: Tuple[str, str]) -> bool:
    """Whether every measure column is numeric; if not, raise the error
    `check_linear_index` gives for the measures in turn (or return False if
    none does, which cannot happen for a non-numeric column)."""
    if all(frames.is_numeric(df, name) for measure in measures for name in measure):
        return True
    for measure in measures:
        check_linear_index(frames.select(df, measure))
    return False


def check_monotonically_increasing_segments(df, categories:List[str], measure:Tuple[str,str]):
    """
    Check that the segments are monotonically increasing;
    Every segment in each category must start at or after the end of the previous segment

    - Note: does not perform a sort. Input data must be pre-sorted by measure[0]
    """
    return _check_measure(df, categories, measure, _MONOTONIC) is None

def check_no_reversed_segments(df, measure:Tuple[str,str]):
    """
    Check that the measure[0] <= measure[1] for every segment

    measure might be `("true_from", "true_to")` for example.
    """
    if isinstance(df, pd.DataFrame):
        return (df[measure[0]]<=df[measure[1]]).all()
    import numpy as np

    start = df[measure[0]].to_numpy().astype(np.float64)
    end = df[measure[1]].to_numpy().astype(np.float64)
    return np.bool_((start <= end).all())


def check_linear_index(measure:Any) -> None:
    """
    Take a dataframe consisting of exactly two numerical columns,
    representing ("slk_from","slk_to") or ("true_from", "true_to")

    Raises and error if there is some problem with the index

    - Non Numeric
    - Reversed From/To
    - Zero Length
    - NaN

    > Note: see `check_linear_index_is_ordered_and_disjoint` for more checks

    ### Example

    ```python
    from pyroads.segmenter._util.check_segmentation import check_linear_index
    
    df = pd.read_excel(...)

    check_linear_index(df[[ "slk_from",  "slk_to"]])
    check_linear_index(df[["true_from", "true_to"]])
    ```
    """
    names = frames.column_names(measure)
    column_names = ', '.join(str(name) for name in names)

    if len(names)!=2:
        raise ValueError(f"A measure must consist of exactly two columns; found ({column_names})")

    for name in names:
        if not frames.is_numeric(measure, name):
            raise TypeError(f"The column {name} is not a numeric dtype; {frames.dtype_of(measure, name)}")

    failure = _check_measure(measure, [], names, _LINEAR)
    if failure is not None:
        raise_linear_index_failure(failure[0], names)


def check_linear_index_is_ordered_and_disjoint(df, measure:Tuple[str,str], categories:List[str]):
    """
    Takes
    - a dataframe `df` 
    - a tuple `measure` (the names of the from/to measure columns
    which define a linear index eg `("true_from","true_to")`)
    - A list of `categories` (column names) by which to group the data before applying the check;
    
    The function will group the dataframe by `categories` then check
    - both `measure` columns are monotonically increasing
    - each row starts at or after the end of the previous row in the same group

    Rows with a missing value in any of `categories` are not checked.
    """
    failure = _check_measure(df, categories, measure, _ORDERED)
    if failure is not None:
        raise_ordered_failure(failure[0], df, measure, categories, failure[1])
