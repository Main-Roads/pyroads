from typing import Any, List, Optional, Tuple
import pandas
import numpy as np

from pyroads import _threads
from pyroads._backend import native
from . import _native_frames as frames
from .check_segmentation import (
    check_linear_index,
    check_linear_index_is_ordered_and_disjoint,
    raise_linear_index_failure,
    raise_ordered_failure,
)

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
        relax_slk_checks:bool=False,
        n_jobs:Optional[int]=None,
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

    Both segmentations must be pandas DataFrames or both Polars DataFrames;
    the result has the same type. In a Polars result, rows without an original
    or additional row hold null in those columns.

    Args:
        original_segmentation: A non-overlapping (in `measure_true`) segmentation over `categories`
        additional_segmentation: used to split `original_segmentation`
        categories: Typically `['road','carriageway']`
        measure_slk: Typically `('slk_from','slk_to')`
        measure_true: Typically `('true_from','true_to')`
        name_original_index: The desired name of the column that will be output into result. The value in this column will be the integer index of the row in `original_segmentation` that corresponds to each row of the `result`. Typically `'original_index'`
        name_additional_index:  The desired name of the column that will be output into result. The value in this column will be the integer index of the row in `original_segmentation` that corresponds to each row of the `result`. Typically `'additional_index'`
        relax_slk_checks:  Relax the ordered and disjoint checks on the addititional_segments dataframe SLK columns. Sometimes it is valid to have an SLK_END < SLK_START when the segment lies inside a point of equation. False by default untill further testing.
        n_jobs: Native threads; see `pyroads.set_num_threads`.
    """
    
    if (name_original_index==name_additional_index):
        raise ValueError(f"`name_original_index` and `name_additional_index` cannot be the same: {name_original_index}")
    
    kind = frames.kind_of(original_segmentation, additional_segmentation)
    if kind == "pandas":
        _check_range_indexes(original_segmentation, additional_segmentation)

    # check that all columns required by the parameters are present
    _check_columns_present("categories",   original_segmentation, categories,   "original_segmentation")
    _check_columns_present("measure_slk",  original_segmentation, measure_slk,  "original_segmentation")
    _check_columns_present("measure_true", original_segmentation, measure_true, "original_segmentation")
    
    _check_columns_present("categories",   additional_segmentation, categories,   "additional_segmentation")
    _check_columns_present("measure_slk",  additional_segmentation, measure_slk,  "additional_segmentation")
    _check_columns_present("measure_true", additional_segmentation, measure_true, "additional_segmentation")

    segmentations = (original_segmentation, additional_segmentation)
    checked = ((*measure_slk, *measure_true), (*measure_true,) if relax_slk_checks else (*measure_slk, *measure_true))
    if not all(frames.is_numeric(frame, name) for frame, names in zip(segmentations, checked) for name in names):
        # Raise the error the first failing check gives.
        for frame, check_slk in ((original_segmentation, True), (additional_segmentation, not relax_slk_checks)):
            if check_slk:
                check_linear_index(frames.select(frame, measure_slk))
            check_linear_index(frames.select(frame, measure_true))
            check_linear_index_is_ordered_and_disjoint(frame, measure_true, categories)

    keys = frames.key_columns(kind, segmentations, categories)
    tables = [
        frames.table(kind, [*frame_keys, *frames.measure_columns(kind, frame, [*measure_slk, *measure_true])])
        for frame_keys, frame in zip(keys, segmentations)
    ]
    failure, true_from, true_to, slk_from, slk_to, original_index, additional_index, key_row, counts = native.overlay_frames(
        *tables, len(categories), relax_slk_checks, _threads.resolve(n_jobs)
    )
    if failure is not None:
        part, measure, check, row = failure
        if measure < 2:
            raise_linear_index_failure(check, measure_true if measure else measure_slk)
        raise_ordered_failure(check, segmentations[part], measure_true, categories, row)

    if kind == "polars":
        import polars as pl

        positions = frames.polars_group_rows(key_row, counts)
        first_only = not len(key_row) or key_row.max() < len(original_segmentation)
        columns: dict[str, Any] = {}
        for category in categories:
            left = original_segmentation[category]
            right = additional_segmentation[category]
            if left.dtype != right.dtype:
                stacked = pl.concat([left.to_frame(), right.to_frame()], how="vertical_relaxed")[category]
            else:
                stacked = left if first_only else pl.concat([left, right], rechunk=False)
            columns[category] = stacked.gather(positions)
        del positions
    else:
        key_row = np.repeat(key_row, counts)
        columns = {category: _key_values(segmentations, category, key_row) for category in categories}
    del key_row
    columns[measure_slk[0]] = slk_from
    columns[measure_slk[1]] = slk_to
    columns[measure_true[0]] = true_from
    columns[measure_true[1]] = true_to
    if kind == "polars":
        columns[name_original_index] = pl.Series(original_index, nan_to_null=True)
        columns[name_additional_index] = pl.Series(additional_index, nan_to_null=True)
        return pl.DataFrame(columns)
    if len(true_from) == 0:
        result: Any = pandas.DataFrame(
            {column: [] for column in [*categories, *measure_slk, *measure_true, name_original_index, name_additional_index]}
        )
        result[name_original_index] = result[name_original_index].astype("f8")
        result[name_additional_index] = result[name_additional_index].astype("f8")
        return result
    columns[name_original_index] = original_index
    columns[name_additional_index] = additional_index
    return pandas.DataFrame(columns, copy=False)


def _key_values(segmentations: Tuple[Any, Any], name: str, key_row: np.ndarray) -> Any:
    """Key column ``name`` at rows of the two segmentations stacked."""
    first, second = segmentations
    n_first = len(first)
    if frames.dtype_of(first, name) != frames.dtype_of(second, name):
        # The stacked column has the two columns' common type.
        stacked = pandas.concat([first[name], second[name]], ignore_index=True)
        return frames.gather(pandas.DataFrame({name: stacked}), name, key_row)
    in_first = key_row < n_first
    if in_first.all():
        return frames.gather(first, name, key_row)
    if not in_first.any():
        return frames.gather(second, name, key_row - n_first)
    head = frames.gather(first, name, key_row[in_first])
    tail = frames.gather(second, name, key_row[~in_first] - n_first)
    order = np.argsort(np.concatenate([np.flatnonzero(in_first), np.flatnonzero(~in_first)]))
    joined = pandas.concat([pandas.Series(head), pandas.Series(tail)], ignore_index=True).take(order)
    return joined.reset_index(drop=True)


def _check_range_indexes(original_segmentation: Any, additional_segmentation: Any) -> None:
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
