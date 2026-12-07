from typing import Any, List, Tuple
import pandas
import numpy as np

from pyroads import _edge
from pyroads._backend import native
from .check_segmentation import check_linear_index, check_linear_index_is_ordered_and_disjoint
from ._kernels import overlay_events_batch

def _check_columns_present(name, df, column_names, df_name):
    if not all(item in df.columns for item in column_names):
        raise ValueError(f"{name} {[column_name for column_name in column_names if column_name not in df.columns]} not in `{df_name}`. Did you mean to use `{df_name}.reset_index(drop=False)`?")


def split_rows_by_segmentation(
        original_segmentation:Any,
        additional_segmentation:Any,
        categories:List[str],
        measure_slk:Tuple[str,str],
        measure_true:Tuple[str,str],
        name_original_index:str,
        name_additional_index:str,
        relax_slk_checks:bool=False
    ):
    """
    Combines two segmentations, returning a new dataframe. The new segmentation will

    - Have a split wherever either of the original dataframes had a split
    - Cover any area that is covered by either of the original dataframes

    NOTE 1: Self-intersecting inputs will produce invalid results!

    NOTE 2: Original indexes are not preserved!!!! the `original_index` and
    `additional_index` returned by this function are integer indexes which can be
    used with `.iloc[]` (not `.loc[]`) to retrieved rows from the original
    dataframes. This limitation may be removed in the future.

    Args:
        original_segmentation: A non-overlapping (in `measure_true`) segmentation over `categories`
        additional_segmentation: used to split `original_segmentation`
        categories: Typically `['road','carriageway']`
        measure_slk: Typically `('slk_from','slk_to')`
        measure_true: Typically `('true_from','true_to')`
        name_original_index: The desired name of the column that will be output into result. The value in this column will be the integer index of the row in `original_segmentation` that corresponds to each row of the `result`. Typically `'original_index'`
        name_additional_index:  The desired name of the column that will be output into result. The value in this column will be the integer index of the row in `original_segmentation` that corresponds to each row of the `result`. Typically `'additional_index'`
        relax_slk_checks:  Relax the ordered and disjoint checks on the addititional_segments dataframe SLK columns. Sometimes it is valid to have an SLK_END < SLK_START when the segment lies inside a point of equation. False by default untill further testing.
    """
    
    if (name_original_index==name_additional_index):
        raise ValueError(f"`name_original_index` and `name_additional_index` cannot be the same: {name_original_index}")
    
    # force the user to drop any multi-index
    if isinstance(original_segmentation.index, pandas.MultiIndex):
        raise ValueError("`original_segmentation` has a MultiIndex which is not supported. Please use `original_segmentation.reset_index()`")
    if isinstance(additional_segmentation.index, pandas.MultiIndex):
        raise ValueError("`additional_segmentation` has a MultiIndex which is not supported. Please use `additional_segmentation.reset_index()`")

    # confirm indexes do not have duplicates
    if original_segmentation.index.has_duplicates:
        raise ValueError("`original_segmentation` has duplicates in its index. Please use `original_segmentation.reset_index()`")
    if additional_segmentation.index.has_duplicates:
        raise ValueError("`additional_segmentation` has duplicates in its index. Please use `additional_segmentation.reset_index()`")

    # since we do not preserve the original indexes due to the problems explained below
    # for now, we will force the user to use a range-index
    if not (original_segmentation.index == pandas.RangeIndex(len(original_segmentation.index))).all():
        raise ValueError("`original_segmentation` index is not a RangeIndex (0,1,2,3,...). This will cause problems downstream due to the index not being preserved. This will be fixed in the future. Please use `original_segmentation.reset_index()`")
    if not (additional_segmentation.index == pandas.RangeIndex(len(additional_segmentation.index))).all():
        raise ValueError("`additional_segmentation` index is not a RangeIndex (0,1,2,3,...). This will cause problems downstream due to the index not being preserved. This will be fixed in the future. Please use `additional_segmentation.reset_index()`")

    # check that all columns required by the parameters are present
    _check_columns_present("categories",   original_segmentation, categories,   "original_segmentation")
    _check_columns_present("measure_slk",  original_segmentation, measure_slk,  "original_segmentation")
    _check_columns_present("measure_true", original_segmentation, measure_true, "original_segmentation")
    
    _check_columns_present("categories",   additional_segmentation, categories,   "additional_segmentation")
    _check_columns_present("measure_slk",  additional_segmentation, measure_slk,  "additional_segmentation")
    _check_columns_present("measure_true", additional_segmentation, measure_true, "additional_segmentation")

    check_linear_index(original_segmentation[list(measure_slk)])
    check_linear_index(original_segmentation[list(measure_true)])
    check_linear_index_is_ordered_and_disjoint(original_segmentation, measure_true, categories)

    if not relax_slk_checks:
        check_linear_index(additional_segmentation[list(measure_slk)])
    check_linear_index(additional_segmentation[list(measure_true)])
    check_linear_index_is_ordered_and_disjoint(additional_segmentation, measure_true, categories)
    

    segmentations = (original_segmentation, additional_segmentation)
    row_counts = [len(segmentation.index) for segmentation in segmentations]
    # Rows of both segmentations, original first; positions are the integer
    # indexes returned in the result.
    keys = pandas.concat([segmentation[categories] for segmentation in segmentations], ignore_index=True)
    df_num = np.repeat(np.array([0, 1], dtype=np.int64), row_counts)
    position = np.concatenate([np.arange(count, dtype=np.int64) for count in row_counts])
    group_code = keys.groupby(categories, sort=True).ngroup().fillna(-1).to_numpy(dtype=np.int64)

    def measure_values(column: str) -> np.ndarray:
        return np.concatenate([segmentation[column].to_numpy(dtype=np.float64) for segmentation in segmentations])

    # Two events per row: a "from" event (type 0) and a "to" event (type 1).
    # Within a group, events are ordered by measure, then row position; from
    # events come before to events, and at the same position the original
    # segmentation's from event comes first and its to event last.
    rows = np.flatnonzero(group_code >= 0)
    event_row = np.concatenate([rows, rows])
    event_type = np.repeat(np.array([0, 1], dtype=np.int64), len(rows))
    event_measure_true = np.concatenate([measure_values(measure_true[0])[rows], measure_values(measure_true[1])[rows]])
    event_measure_slk = np.concatenate([measure_values(measure_slk[0])[rows], measure_values(measure_slk[1])[rows]])
    event_df_key = np.where(event_type == 0, df_num[event_row], 1 - df_num[event_row])
    # Order like np.lexsort((df_key, type, position, measure, group)).
    tie = (position[event_row] * 2 + event_type) * 2 + event_df_key
    order = native.order_events(
        np.ascontiguousarray(group_code[event_row], dtype=np.int64),
        np.ascontiguousarray(event_measure_true, dtype=np.float64),
        np.ascontiguousarray(tie, dtype=np.int64),
        int(group_code.max(initial=-1)) + 1,
    )
    event_row = event_row[order]
    event_groups = group_code[event_row]
    group_count = int(event_groups.max(initial=-1)) + 1
    group_offsets = np.zeros(group_count + 1, dtype=np.int64)
    np.cumsum(np.bincount(event_groups, minlength=group_count), out=group_offsets[1:])

    true_from, true_to, slk_from, slk_to, original_index, additional_index, row_offsets = overlay_events_batch(
        event_measure_true[order],
        event_measure_slk[order],
        event_type[order],
        df_num[event_row],
        position[event_row],
        group_offsets,
    )
    row_counts_per_group = np.diff(np.asarray(row_offsets, dtype=np.int64))
    if row_counts_per_group.sum() == 0:
        result: Any = pandas.DataFrame(
            {column: [] for column in [*categories, *measure_slk, *measure_true, name_original_index, name_additional_index]}
        )
    else:
        group_row = event_row[group_offsets[:-1]]
        result_columns: dict[str, Any] = {}
        rows = np.repeat(group_row, row_counts_per_group)
        for category in categories:
            result_columns[category] = _edge.gather(keys[category], rows)
        result_columns[measure_slk[0]] = np.asarray(slk_from)
        result_columns[measure_slk[1]] = np.asarray(slk_to)
        result_columns[measure_true[0]] = np.asarray(true_from)
        result_columns[measure_true[1]] = np.asarray(true_to)
        result_columns[name_original_index] = np.where(np.asarray(original_index) >= 0, original_index, np.nan)
        result_columns[name_additional_index] = np.where(np.asarray(additional_index) >= 0, additional_index, np.nan)
        result = pandas.DataFrame(result_columns)
    # TODO: `name_original_index` and `name_additional_index` would be integers if every row had a value.
    result[name_original_index] = result[name_original_index].astype("f8")
    result[name_additional_index] = result[name_additional_index].astype("f8")
    return result
