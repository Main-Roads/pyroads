from __future__ import annotations

from collections.abc import Hashable
from typing import Any, Optional

import numpy.typing as npt
import pandas as pd

from pyroads import _threads
from pyroads._backend import native
from .. import _native_frames as frames
from ..check_segmentation import measures_are_numeric, raise_linear_index_failure, raise_ordered_failure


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
    n_jobs: Optional[int] = None,
) -> Any:
    """Return intervals grouped by their active cross-section categories.

    The input must be disjoint within each group and cross-section-category
    combination. Returned overlaps are measured in the true measure.

    ``segmentation`` may be a pandas or a Polars DataFrame; the result has the
    same type. For Polars input, ``original_index`` holds row positions.
    ``n_jobs`` sets the native threads (see :func:`pyroads.set_num_threads`).
    """
    kind = frames.kind_of(segmentation)
    measures_are_numeric(segmentation, measure_slk, measure_true)
    if not group_categories:
        raise ValueError("No group keys passed!")
    categories = [*group_categories, *cross_section_categories]
    keys = frames.key_columns(kind, [segmentation], categories)[0]
    measures = frames.measure_columns(kind, segmentation, [*measure_slk, *measure_true])
    failure, section, true_from, true_to, slk_from, slk_to, overlap, rows = native.cross_sections_frame(
        frames.table(kind, [*keys, *measures]),
        len(group_categories),
        len(cross_section_categories),
        _threads.resolve(n_jobs),
    )
    if failure is not None:
        _, measure, check, row = failure
        if measure < 2:
            raise_linear_index_failure(check, measure_true if measure else measure_slk)
        raise_ordered_failure(check, segmentation, measure_true, categories, row)

    output_columns = [
        out_col_name_cross_section_number,
        *categories,
        *measure_true,
        *measure_slk,
        out_col_name_original_index,
        out_col_name_overlap,
    ]
    if kind == "pandas" and len(section) == 0:
        return pd.DataFrame([], columns=pd.Index(output_columns))
    columns: dict[Hashable, Any] = {out_col_name_cross_section_number: section}
    for column in categories:
        columns[column] = frames.gather(segmentation, column, rows)
    columns[measure_true[0]] = true_from
    columns[measure_true[1]] = true_to
    columns[measure_slk[0]] = slk_from
    columns[measure_slk[1]] = slk_to
    if kind == "pandas":
        columns[out_col_name_original_index] = _inferred(segmentation.index.to_numpy()[rows])
        columns[out_col_name_overlap] = overlap
        return pd.DataFrame(columns, copy=False)
    import polars as pl

    columns[out_col_name_original_index] = rows
    columns[out_col_name_overlap] = overlap
    return pl.DataFrame({str(name): value for name, value in columns.items()})


def cross_sections_normalised(
    segmentation: Any,
    group_categories: list[str],
    cross_section_categories: list[str],
    measure_slk: tuple[str, str],
    measure_true: tuple[str, str],
    out_col_name_cross_section_number: str = "cross_section_number",
    out_col_name_original_index: str = "original_index",
    out_col_name_overlap: str = "overlap",
    n_jobs: Optional[int] = None,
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
        n_jobs=n_jobs,
    )
    group_columns = [out_col_name_cross_section_number, *group_categories, *measure_true, *measure_slk]
    cross_section_columns = [
        out_col_name_cross_section_number,
        *cross_section_categories,
        out_col_name_original_index,
        out_col_name_overlap,
    ]
    if isinstance(result, pd.DataFrame):
        group_table = result[group_columns].drop_duplicates().reset_index(drop=True)
        return group_table, result[cross_section_columns]
    return result.select(group_columns).unique(maintain_order=True), result.select(cross_section_columns)
