


from typing import Any, List, Tuple
import pandas
import numpy as np

from pyroads._backend import announce_fallback

try:
    import pyroads._native as _rust_native
except ImportError:
    _rust_native = None
CATEGORY_COLUMN_NAME = "seg.ctg"


class _SortedRows:
    """Rows of ``data`` in the order of ``data.sort_values(by=[*categories, measure])``.

    Provides the sorted index, measure columns as float arrays, and a mask of
    rows where any category differs from the previous row (missing values
    never match, as with ``DataFrame.ne``).
    """

    def __init__(self, data: Any, categories: List[str], measure: str):
        self.order: Any = None
        sorted_codes = self._sorted_codes(data, categories, measure)
        if sorted_codes is None:
            # Unusual inputs (no categories, unorderable values, missing
            # measures) keep using pandas.
            data = data.sort_values(by=[*categories, measure])
            self.index = data.index
            self._data = data
            category_values = data[categories]
            self.boundaries = category_values.ne(category_values.shift()).any(axis=1).to_numpy(copy=True)
            return
        self._data = data
        self.index = data.index if self.order is None else data.index[self.order]
        boundaries = np.zeros(len(data), dtype=bool)
        for codes in sorted_codes:
            boundaries[1:] |= (codes[1:] != codes[:-1]) | (codes[1:] < 0) | (codes[:-1] < 0)
        self.boundaries = boundaries

    def _sorted_codes(self, data: Any, categories: List[str], measure: str) -> Any:
        if not categories:
            return None
        try:
            measure_values = data[measure].to_numpy(dtype=np.float64)
            codes = [pandas.factorize(data[category], sort=True)[0] for category in categories]
        except (TypeError, ValueError):
            return None
        if np.isnan(measure_values).any():
            return None
        # One integer key ordered like the category columns; missing values sort last.
        category_key = np.zeros(len(data), dtype=np.int64)
        for code in codes:
            cardinality = int(code.max(initial=-1)) + 2
            if int(category_key.max(initial=0)) + 1 > np.iinfo(np.int64).max // cardinality:
                category_key = np.unique(category_key, return_inverse=True)[1].astype(np.int64)
            category_key = category_key * cardinality + np.where(code < 0, cardinality - 1, code)
        previous_key, next_key = category_key[:-1], category_key[1:]
        out_of_order = (previous_key > next_key) | (
            (previous_key == next_key) & (measure_values[:-1] > measure_values[1:])
        )
        if out_of_order.any():
            if _rust_native is not None:
                self.order = np.asarray(_rust_native.order_by_key_and_measure(
                    np.ascontiguousarray(category_key), np.ascontiguousarray(measure_values)
                ))
            else:
                order = np.argsort(measure_values, kind="stable")
                self.order = order[np.argsort(category_key[order], kind="stable")]
            codes = [code[self.order] for code in codes]
        return codes

    def column(self, name: str) -> np.ndarray:
        values = self._data[name].to_numpy(dtype=np.float64)
        return values if self.order is None else values[self.order]



def segment_by_categories_and_slk_discontinuities(
        data:Any,
        categories:List[str],
        measure_slk:Tuple[str,str],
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
        See example below for suggested usage.
        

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
    
    measure_from, measure_to = measure_slk
    rows = _SortedRows(data, categories, measure_from)
    boundaries = rows.boundaries
    if len(boundaries) == 0:
        return pandas.Series(dtype="u8", index=rows.index)
    boundaries[0] = True
    slk_from = rows.column(measure_from)
    slk_to = rows.column(measure_to)
    if _rust_native is not None:
        segment_ids = _rust_native.segment_ids_by_discontinuity(
            np.ascontiguousarray(boundaries, dtype=np.uint8),
            np.ascontiguousarray(slk_from),
            np.ascontiguousarray(slk_to),
        )
    else:
        announce_fallback()
        discontinuities = np.around(slk_to[:-1], 3) != np.around(slk_from[1:], 3)
        boundaries[1:] |= discontinuities
        segment_ids = np.cumsum(boundaries, dtype=np.int64) - 1
    return pandas.Series(segment_ids.astype("u8"), index=rows.index)

def segment_by_categories_and_slk_true_discontinuities(
        data:Any,
        categories:List[str],
        measure_slk:Tuple[str,str],
        measure_true:Tuple[str,str]
    ) -> pandas.Series:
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
        See example below for suggested usage.
        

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
    
    measure_slk_from, measure_slk_to = measure_slk
    measure_true_from, measure_true_to = measure_true

    rows = _SortedRows(data, categories, measure_true_from)
    category_boundaries = rows.boundaries
    if len(category_boundaries) == 0:
        return pandas.Series(dtype="u8", index=rows.index)
    category_boundaries[0] = True
    slk_from = rows.column(measure_slk_from)
    slk_to = rows.column(measure_slk_to)
    true_from = rows.column(measure_true_from)
    true_to = rows.column(measure_true_to)

    if _rust_native is not None:
        segment_ids = _rust_native.segment_ids_by_true_discontinuity(
            np.ascontiguousarray(category_boundaries, dtype=np.uint8),
            np.ascontiguousarray(slk_from),
            np.ascontiguousarray(slk_to),
            np.ascontiguousarray(true_from),
            np.ascontiguousarray(true_to),
        )
    else:
        announce_fallback()
        slk_discontinuities = np.around(slk_to[:-1], 3) != np.around(slk_from[1:], 3)
        true_discontinuities = np.around(true_to[:-1], 3) != np.around(true_from[1:], 3)

        boundaries = category_boundaries.copy()
        boundaries[1:] |= slk_discontinuities | true_discontinuities
        segment_ids = np.cumsum(boundaries, dtype=np.int64) - 1

    return pandas.Series(segment_ids.astype("u8"), index=rows.index)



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
