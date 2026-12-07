from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from pyroads import _edge
from pyroads._backend import native
from ..check_segmentation import check_linear_index, check_linear_index_is_ordered_and_disjoint


def _lexicographic_rank(keys: list[npt.NDArray[np.int64]]) -> npt.NDArray[np.int64]:
    """Dense rank of rows ordered lexicographically by `keys` (first key is most significant)."""
    count = len(keys[0])
    order = np.lexsort(keys[::-1])
    changed = np.zeros(count, dtype=bool)
    for key in keys:
        sorted_key = key[order]
        changed[1:] |= sorted_key[1:] != sorted_key[:-1]
    rank = np.empty(count, dtype=np.int64)
    rank[order] = np.cumsum(changed)
    return rank


def _category_sort_keys(column: pd.Series) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Ascending and descending sort keys matching `sort_values` with missing values last."""
    codes, uniques = pd.factorize(column, sort=True)
    missing = codes < 0
    ascending = np.where(missing, len(uniques), codes).astype(np.int64)
    descending = np.where(missing, len(uniques), len(uniques) - 1 - codes).astype(np.int64)
    return ascending, descending


def _inferred(values: npt.NDArray[Any]) -> Any:
    """Infer a column dtype the same way `pd.DataFrame(list_of_rows)` would."""
    if values.dtype == object:
        return pd.Series(values).infer_objects()
    return values


def cross_sections(
    segmentation: Any,
    group_categories: list[str],
    cross_section_categories: list[str],
    measure_slk: tuple[str, str],
    measure_true: tuple[str, str],
    out_col_name_cross_section_number: str = "cross_section_number",
    out_col_name_original_index: str = "original_index",
    out_col_name_overlap: str = "overlap",
) -> pd.DataFrame:
    """Return intervals grouped by their active cross-section categories.

    The input must be disjoint within each group and cross-section-category
    combination. Returned overlaps are measured in the true measure.
    """
    check_linear_index(segmentation[list(measure_slk)])
    check_linear_index(segmentation[list(measure_true)])
    check_linear_index_is_ordered_and_disjoint(
        segmentation, measure_true, [*group_categories, *cross_section_categories]
    )
    output_columns = pd.Index([
        out_col_name_cross_section_number,
        *group_categories,
        *cross_section_categories,
        *measure_true,
        *measure_slk,
        out_col_name_original_index,
        out_col_name_overlap,
    ])
    group_by = group_categories[0] if len(group_categories) == 1 else group_categories
    group_codes = segmentation.groupby(group_by, sort=True).ngroup().fillna(-1).to_numpy(dtype=np.int64)
    rows = np.flatnonzero(group_codes >= 0)
    group_codes = group_codes[rows]
    row_count = len(rows)

    category_keys = [_category_sort_keys(segmentation[column].iloc[rows]) for column in cross_section_categories]
    path_ascending = _lexicographic_rank([keys[0] for keys in category_keys])
    path_descending = _lexicographic_rank([keys[1] for keys in category_keys])

    # Ends sort before starts at the same measure; starts follow ascending
    # category order and ends descending order, as in the original sweep.
    event_row = np.concatenate([np.arange(row_count), np.arange(row_count)])
    event_type = np.repeat(np.array([0, 1], dtype=np.int64), row_count)
    event_measure_true = np.concatenate([
        segmentation[measure_true[0]].to_numpy(dtype=np.float64)[rows],
        segmentation[measure_true[1]].to_numpy(dtype=np.float64)[rows],
    ])
    event_measure_slk = np.concatenate([
        segmentation[measure_slk[0]].to_numpy(dtype=np.float64)[rows],
        segmentation[measure_slk[1]].to_numpy(dtype=np.float64)[rows],
    ])
    event_group = np.concatenate([group_codes, group_codes])
    event_path_key = np.concatenate([path_ascending, path_descending])
    # Order like np.lexsort((path, 1 - type, measure, group)).
    tie = (1 - event_type) * (int(event_path_key.max(initial=0)) + 1) + event_path_key
    order = native.order_events(
        np.ascontiguousarray(event_group, dtype=np.int64),
        np.ascontiguousarray(event_measure_true, dtype=np.float64),
        np.ascontiguousarray(tie, dtype=np.int64),
        int(group_codes.max(initial=-1)) + 1,
    )

    event_row = event_row[order]
    event_type = event_type[order]
    # Sources are numbered by the order of their start events.
    row_source = np.empty(row_count, dtype=np.int64)
    row_source[event_row[event_type == 0]] = np.arange(row_count, dtype=np.int64)
    group_offsets = np.zeros(int(group_codes.max(initial=-1)) + 2, dtype=np.int64)
    np.cumsum(2 * np.bincount(group_codes, minlength=len(group_offsets) - 1), out=group_offsets[1:])

    outputs = native.cross_sections_batch(
        np.ascontiguousarray(event_measure_true[order]),
        np.ascontiguousarray(event_measure_slk[order]),
        np.ascontiguousarray(event_type),
        np.ascontiguousarray(path_ascending[event_row]),
        np.ascontiguousarray(row_source[event_row]),
        group_offsets,
    )
    true_from, true_to, slk_from, slk_to, _path, source, overlap, section = (np.asarray(output) for output in outputs)
    if len(section) == 0:
        return pd.DataFrame([], columns=output_columns)

    source_row = np.empty(row_count, dtype=np.int64)
    source_row[row_source] = np.arange(row_count, dtype=np.int64)
    output_rows = rows[source_row[source]]
    columns: dict[Hashable, Any] = {out_col_name_cross_section_number: section}
    for column in [*group_categories, *cross_section_categories]:
        columns[column] = _edge.gather(segmentation[column], output_rows)
    columns[measure_true[0]] = true_from
    columns[measure_true[1]] = true_to
    columns[measure_slk[0]] = slk_from
    columns[measure_slk[1]] = slk_to
    columns[out_col_name_original_index] = _inferred(segmentation.index.to_numpy()[output_rows])
    columns[out_col_name_overlap] = overlap
    return pd.DataFrame(columns)


def cross_sections_normalised(
    segmentation: pd.DataFrame,
    group_categories: list[str],
    cross_section_categories: list[str],
    measure_slk: tuple[str, str],
    measure_true: tuple[str, str],
    out_col_name_cross_section_number: str = "cross_section_number",
    out_col_name_original_index: str = "original_index",
    out_col_name_overlap: str = "overlap",
):
    """Return a group table and normalized cross-section table."""
    result = cross_sections(
        segmentation=segmentation,
        group_categories=group_categories,
        cross_section_categories=cross_section_categories,
        measure_slk=measure_slk,
        measure_true=measure_true,
        out_col_name_cross_section_number=out_col_name_cross_section_number,
        out_col_name_original_index=out_col_name_original_index,
        out_col_name_overlap=out_col_name_overlap,
    )
    group_table = result[[
        out_col_name_cross_section_number,
        *group_categories,
        *measure_true,
        *measure_slk,
    ]].drop_duplicates().reset_index(drop=True)
    cross_section_table = result[[
        out_col_name_cross_section_number,
        *cross_section_categories,
        out_col_name_original_index,
        out_col_name_overlap,
    ]]
    return group_table, cross_section_table
