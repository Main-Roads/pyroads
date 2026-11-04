import numpy as np
import pandas as pd
from typing import Any, List, Tuple


def _grouped_measures(df, categories: List[str], measure: Tuple[str, str]):
    """Return group codes and measure columns for rows with complete keys, stably sorted by group.

    Groups are numbered in sorted key order, the order `df.groupby(categories)` iterates them.
    """
    by: Any = categories[0] if len(categories) == 1 else categories
    codes = df.groupby(by, sort=True).ngroup().fillna(-1).to_numpy(dtype=np.int64)
    rows = np.flatnonzero(codes >= 0)
    rows = rows[np.argsort(codes[rows], kind="stable")]
    return (
        codes[rows],
        rows,
        df[measure[0]].to_numpy()[rows],
        df[measure[1]].to_numpy()[rows],
    )


def _group_label(df, categories: List[str], row: int):
    values = [df[category].iloc[row] for category in categories]
    values = [value.item() if isinstance(value, np.generic) else value for value in values]
    return values[0] if len(categories) == 1 else tuple(values)


def check_monotonically_increasing_segments(df, categories:List[str], measure:Tuple[str,str]):
    """
    Check that the segments are monotonically increasing;
    Every segment in each category must start at or after the end of the previous segment

    - Note: does not perform a sort. Input data must be pre-sorted by measure[0]
    """
    codes, _rows, measure_from, measure_to = _grouped_measures(df, categories, measure)
    if len(codes) == 0:
        return True
    previous_to = np.empty(len(codes), dtype=np.result_type(measure_to.dtype, np.int64))
    previous_to[1:] = measure_to[:-1]
    group_start = np.ones(len(codes), dtype=bool)
    group_start[1:] = codes[1:] != codes[:-1]
    previous_to[group_start] = 0
    return bool(np.all(measure_from >= previous_to))

def check_no_reversed_segments(df, measure:Tuple[str,str]):
    """
    Check that the measure[0] <= measure[1] for every segment

    measure might be `("true_from", "true_to")` for example.
    """
    return (df[measure[0]]<=df[measure[1]]).all()


def check_linear_index(measure:pd.DataFrame) -> None:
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
    column_names = ', '.join(measure.columns.to_list())

    if len(measure.columns)!=2:
        raise ValueError(f"A measure must consist of exactly two columns; found ({column_names})")

    if not pd.api.types.is_numeric_dtype(measure.dtypes.iloc[0]):
        raise TypeError(f"The column {measure.columns[0]} is not a numeric dtype; {measure.dtypes.iloc[0]}")

    if not pd.api.types.is_numeric_dtype(measure.dtypes.iloc[1]):
        raise TypeError(f"The column {measure.columns[1]} is not a numeric dtype; {measure.dtypes.iloc[1]}")

    if measure.isna().sum().sum() > 0:
        raise ValueError(
            f"The columns ({column_names}) contain at least one NaN value"
        )

    if (measure.iloc[:,0] > measure.iloc[:,1]).any():
        raise ValueError(
            f"The columns ({column_names}) contain at least one row where the first column is greater than the second"
        )
    
    if (measure.iloc[:,0] == measure.iloc[:,1]).any():
        raise ValueError(
            f"The columns ({column_names}) contain at least one zero length segment"
        )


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

    codes, rows, measure_from, measure_to = _grouped_measures(df, categories, measure)
    same_group = codes[1:] == codes[:-1]
    # Comparisons are written so that NaN counts as a failure.
    failures = (
        same_group & ~(measure_from[1:] >= measure_from[:-1]),
        same_group & ~(measure_to[1:] >= measure_to[:-1]),
        same_group & ~(measure_from[1:] >= measure_to[:-1]),
    )
    failing_groups = [codes[1:][failure] for failure in failures]
    first_group = min((int(groups[0]) for groups in failing_groups if len(groups)), default=None)
    if first_group is None:
        return
    check = next(index for index, groups in enumerate(failing_groups) if len(groups) and groups[0] == first_group)
    group_index = _group_label(df, categories, int(rows[np.searchsorted(codes, first_group)]))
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
