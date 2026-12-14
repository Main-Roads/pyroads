


from typing import Any, List, Optional, Tuple
import pandas
import numpy as np

from pyroads import _threads
from pyroads._backend import native
from . import _native_frames as frames

CATEGORY_COLUMN_NAME = "seg.ctg"


def _segment_ids(
    data: Any,
    categories: List[str],
    measure_slk: Tuple[str, str],
    measure_true: Optional[Tuple[str, str]],
    n_jobs: Optional[int] = None,
) -> Any:
    """Segment ids of ``data`` sorted by ``categories`` then the true (or SLK) start.

    pandas input gives a Series in that sorted order, labelled by ``data``'s
    index; Polars input gives a Series in input row order.
    """
    kind = frames.kind_of(data)
    measures = [*measure_slk, *(measure_true or ())]
    keys = None
    if categories and all(frames.is_numeric(data, name) for name in measures):
        try:
            keys = frames.key_columns(kind, [data], categories, strict=True)[0]
        except TypeError:
            keys = None
    if keys is None:
        return _segment_ids_by_sorting(data, kind, categories, measure_slk, measure_true)
    table = frames.table(kind, [*keys, *frames.measure_columns(kind, data, measures)])
    ids, order = native.segment_ids_frame(table, len(keys), measure_true is not None, _threads.resolve(n_jobs))
    if kind == "pandas":
        return pandas.Series(ids, index=data.index if len(order) == 0 else data.index[order])
    import polars as pl

    if len(order):
        ids_by_row = np.empty_like(ids)
        ids_by_row[order] = ids
        ids = ids_by_row
    return pl.Series("", ids, dtype=pl.UInt64)


def _segment_ids_by_sorting(
    data: Any,
    kind: str,
    categories: List[str],
    measure_slk: Tuple[str, str],
    measure_true: Optional[Tuple[str, str]],
) -> Any:
    """Unusual inputs (no categories, values pandas cannot sort, non-numeric
    measures) are sorted by pandas, as before."""
    if kind == "polars":
        import polars as pl
        from pyroads._dataframe import _to_pandas

        result = _segment_ids_by_sorting(_to_pandas(data), "pandas", categories, measure_slk, measure_true)
        return pl.Series("", result.sort_index().to_numpy(), dtype=pl.UInt64)
    measure_from = (measure_true or measure_slk)[0]
    data = data.sort_values(by=[*categories, measure_from])
    category_values = data[categories]
    boundaries = category_values.ne(category_values.shift()).any(axis=1).to_numpy(copy=True)
    if len(boundaries) == 0:
        return pandas.Series(dtype="u8", index=data.index)
    boundaries[0] = True

    def column(name: str) -> np.ndarray:
        return np.ascontiguousarray(data[name].to_numpy(dtype=np.float64))

    if measure_true is None:
        segment_ids = native.segment_ids_by_discontinuity(
            np.ascontiguousarray(boundaries, dtype=np.uint8), column(measure_slk[0]), column(measure_slk[1])
        )
    else:
        segment_ids = native.segment_ids_by_true_discontinuity(
            np.ascontiguousarray(boundaries, dtype=np.uint8),
            column(measure_slk[0]),
            column(measure_slk[1]),
            column(measure_true[0]),
            column(measure_true[1]),
        )
    return pandas.Series(segment_ids.astype("u8"), index=data.index)


def segment_by_categories_and_slk_discontinuities(
        data:Any,
        categories:List[str],
        measure_slk:Tuple[str,str],
        n_jobs:Optional[int]=None,
    ):
    """
    Returns a series containing integer segment labels:
    A new 'segment' is started whenever one of the `categories` changes or
    any time there is a discontinuity in the slk measure.
    
    
    Please Note:
    
    - For each unique combination of `categories` in the input `data`, the range `slk_from` to `slk_to` for observations **must** be non-overlapping.
    - No check is made for overlapping observations in this function, it is actually very computationally intensive to do so. I might write a utility that does it one day.
    - Weird stuff will happen if there are overlaps
    - You have been warned

    Internally, data is sorted by the `categories` (in order provided) then by 
    `measure_slk[0]` prior to seeking discontinuities then labeling.

    Args:
        data (pandas.DataFrame):       data to be segmented
        categories (list[str]):        column names of categories to segment by; eg ["road", "cwy"] or ["road", "cwy", "xsp"]
        measure_slk (tuple[str,str]):  column names of slk measure to segment by; eg ("slk_from", "slk_to")
    Returns:
        pandas.Series: A series of integers which label the segment_id of each row.
        A series with an index that is compatible
        with the input `data` such that it can be easily joined or assigned to the original dataframe.
        See example below for suggested usage. For a Polars `data`, a Polars
        Series in the row order of `data`.
        

    Example:
    
    ```python
    df["segment_id"] = segment_by_categories_and_slk_true_discontinuities(
        data         = df,
        categories   = ["road", "cwy", "xsp"],
        measure_slk  = ("slk_from", "slk_to"),
        measure_true = ("true_from", "true_to")
    )
    ```
    """
    
    return _segment_ids(data, categories, measure_slk, None, n_jobs)

def segment_by_categories_and_slk_true_discontinuities(
        data:Any,
        categories:List[str],
        measure_slk:Tuple[str,str],
        measure_true:Tuple[str,str],
        n_jobs:Optional[int]=None,
    ) -> Any:
    """
    Returns a series containing integer segment labels:
    A new 'segment' is started whenever one of the `categories` changes or
    any time there is a discontinuity in the slk and/or true measure.
    
    
    Please Note:
    
    - For each unique combination of `categories` in the input `data`, the range `true_from` to `true_to` for observations **must** be non-overlapping.
    - No check is made for overlapping observations in this function, it is actually very computationally intensive to do so. I might write a utility that does it one day.
    - Weird stuff will happen if there are overlaps
    - You have been warned

    Internally, data is sorted by the `categories` (in order provided) then by 
    `measure_true[0]` prior to seeking discontinuities then labeling.

    Args:
        data (pandas.DataFrame):       data to be segmented
        categories (list[str]):        column names of categories to segment by; eg ["road", "cwy"] or ["road", "cwy", "xsp"]
        measure_slk (tuple[str,str]):  column names of slk measure to segment by; eg ("slk_from", "slk_to")
        measure_true (tuple[str,str]): column names of true measure to segment by; eg ("true_from", "true_to")
    Returns:
        pandas.Series: A series of integers which label the segment_id of each row.
        A series with an index that is compatible
        with the input `data` such that it can be easily joined or assigned to the original dataframe.
        See example below for suggested usage. For a Polars `data`, a Polars
        Series in the row order of `data`.
        

    Example:
    
    ```python
    df["segment_id"] = segment_by_categories_and_slk_true_discontinuities(
        data         = df,
        categories   = ["road", "cwy", "xsp"],
        measure_slk  = ("slk_from", "slk_to"),
        measure_true = ("true_from", "true_to")
    )
    ```

    """
    
    return _segment_ids(data, categories, measure_slk, measure_true, n_jobs)



def segment_by_cross_section(
        data,
        categories:List[str],
        lane_category:str,
        measure_slk:Tuple[str,str],
        measure_true:Tuple[str,str]
    ):
    """
    Returns a series containing integer segment labels:
    A new 'segment' is started whenever one of the `categories` changes or
    """
    raise NotImplementedError("Cross-section segmentation is not implemented yet")
