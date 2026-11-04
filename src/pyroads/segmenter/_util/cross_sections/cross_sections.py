from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from pyroads._backend import announce_fallback
from ..check_segmentation import check_linear_index, check_linear_index_is_ordered_and_disjoint
from .._kernels import _cross_sections_numba, _rust_native


class CN:
    group_number = "__group_number__"
    event_measure_true = "__event_measure_true__"
    event_measure_slk = "__event_measure_slk__"
    event_type = "__event_type__"
    event_measure_diff = "__event_measure_diff__"


Snapshot = tuple[tuple[Hashable, ...], tuple[tuple[Hashable, float], ...]]
Transition = tuple[float, float, float, float, tuple[Snapshot, ...]]


def _active_cross_section_snapshots(
    events: pd.DataFrame,
    cross_section_categories: list[str],
) -> list[tuple[Snapshot, ...]]:
    active: dict[tuple[Hashable, ...], dict[Hashable, int]] = {}
    snapshots: list[tuple[Snapshot, ...]] = []
    event_columns = [*cross_section_categories, CN.event_type]

    for row in events[event_columns].itertuples(index=True, name=None):
        event_index = row[0]
        category_path = tuple(row[1:1 + len(cross_section_categories)])
        path_data = active.setdefault(category_path, {})
        if row[-1] == "start":
            path_data[event_index] = 1
        else:
            path_data.pop(event_index, None)
            if not path_data:
                del active[category_path]
        snapshots.append(tuple(
            (path, tuple(path_data.items()))
            for path, path_data in active.items()
        ))
    return snapshots


def _merge_snapshot_data(left: tuple[Snapshot, ...], right: tuple[Snapshot, ...]) -> tuple[Snapshot, ...]:
    merged = []
    for (left_path, left_data), (right_path, right_data) in zip(left, right):
        if left_path != right_path:
            raise ValueError("Cannot merge cross-section snapshots with different paths")
        data_by_index: dict[Hashable, float] = {}
        for index, value in (*left_data, *right_data):
            data_by_index[index] = data_by_index.get(index, 0) + value
        merged.append((left_path, tuple(sorted(data_by_index.items()))))
    return tuple(merged)


def _merge_cross_section_transitions(
    event_rows: list[tuple[float, float, float, tuple[Snapshot, ...]]],
) -> list[Transition]:
    transitions: list[Transition] = []
    for row_index in range(1, len(event_rows)):
        previous = event_rows[row_index - 1]
        current = event_rows[row_index]
        if current[2] <= 0:
            continue
        transition_length = current[0] - previous[0]
        weighted_snapshot = tuple(
            (path, tuple((index, transition_length * value) for index, value in path_data))
            for path, path_data in previous[3]
        )
        transition: Transition = (previous[0], current[0], previous[1], current[1], weighted_snapshot)
        previous_paths = tuple(item[0] for item in transitions[-1][4]) if transitions else ()
        current_paths = tuple(item[0] for item in transition[4])
        if transitions and previous_paths == current_paths:
            previous_transition = transitions[-1]
            transitions[-1] = (
                previous_transition[0],
                transition[1],
                previous_transition[2],
                transition[3],
                _merge_snapshot_data(previous_transition[4], transition[4]),
            )
        else:
            transitions.append(transition)
    return transitions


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


def _cross_sections_batch_numba(
    measure_true: npt.NDArray[np.float64],
    measure_slk: npt.NDArray[np.float64],
    event_type: npt.NDArray[np.int64],
    event_path: npt.NDArray[np.int64],
    event_source: npt.NDArray[np.int64],
    group_offsets: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[Any], ...]:
    """Run the Numba kernel per group with the same contract as `_native.cross_sections_batch`."""
    results: list[list[npt.NDArray[Any]]] = []
    section_offset = 0
    for start, end in zip(group_offsets[:-1], group_offsets[1:]):
        if start == end:
            continue
        unique_paths, local_path = np.unique(event_path[start:end], return_inverse=True)
        source_offset = int(event_source[start:end].min())
        local_source = event_source[start:end] - source_offset
        capacity = 2 * (end - start) + 16
        while True:
            outputs = [np.empty(capacity, dtype=dtype) for dtype in _CROSS_SECTION_DTYPES]
            count = _cross_sections_numba(
                measure_true[start:end],
                measure_slk[start:end],
                event_type[start:end],
                local_path.astype(np.int64),
                local_source.astype(np.int64),
                *outputs,
            )
            if count <= capacity:
                break
            capacity = count
        outputs = [output[:count] for output in outputs]
        outputs[4] = unique_paths[np.asarray(outputs[4], dtype=np.int64)]
        outputs[5] = outputs[5] + source_offset
        if count:
            outputs[7] = outputs[7] + section_offset
            section_offset = int(outputs[7][-1]) + 1
        results.append(outputs)
    if not results:
        return tuple(np.empty(0, dtype=dtype) for dtype in _CROSS_SECTION_DTYPES)
    return tuple(np.concatenate(parts) for parts in zip(*results))


_CROSS_SECTION_DTYPES = (
    np.float64, np.float64, np.float64, np.float64, np.int64, np.int64, np.float64, np.int64,
)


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
    if _rust_native is None:
        if _cross_sections_numba is None:
            return _cross_sections_python(
                segmentation, group_categories, cross_section_categories, measure_slk, measure_true, output_columns
            )
        announce_fallback()
        kernel: Any = _cross_sections_batch_numba
    else:
        kernel = _rust_native.cross_sections_batch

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
    order = np.lexsort((event_path_key, 1 - event_type, event_measure_true, event_group))

    event_row = event_row[order]
    event_type = event_type[order]
    # Sources are numbered by the order of their start events.
    row_source = np.empty(row_count, dtype=np.int64)
    row_source[event_row[event_type == 0]] = np.arange(row_count, dtype=np.int64)
    group_offsets = np.zeros(int(group_codes.max(initial=-1)) + 2, dtype=np.int64)
    np.cumsum(2 * np.bincount(group_codes, minlength=len(group_offsets) - 1), out=group_offsets[1:])

    outputs = kernel(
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
        columns[column] = _inferred(segmentation[column].to_numpy()[output_rows])
    columns[measure_true[0]] = true_from
    columns[measure_true[1]] = true_to
    columns[measure_slk[0]] = slk_from
    columns[measure_slk[1]] = slk_to
    columns[out_col_name_original_index] = _inferred(segmentation.index.to_numpy()[output_rows])
    columns[out_col_name_overlap] = overlap
    return pd.DataFrame(columns)


def _cross_sections_python(
    segmentation: Any,
    group_categories: list[str],
    cross_section_categories: list[str],
    measure_slk: tuple[str, str],
    measure_true: tuple[str, str],
    output_columns: pd.Index,
) -> pd.DataFrame:
    """Reference implementation used when neither the Rust nor the Numba kernel is available."""
    output_rows = []
    group_by = group_categories[0] if len(group_categories) == 1 else group_categories
    for group_counter, (group_index, group) in enumerate(segmentation.groupby(group_by)):
        group = group[[*group_categories, *cross_section_categories, *measure_true, *measure_slk]]
        start_events = group.copy().sort_values(by=cross_section_categories, ascending=True)
        start_events[CN.event_measure_true] = start_events[measure_true[0]]
        start_events[CN.event_measure_slk] = start_events[measure_slk[0]]
        start_events[CN.event_type] = "start"
        end_events = group.copy().sort_values(by=cross_section_categories, ascending=False)
        end_events[CN.event_measure_true] = end_events[measure_true[1]]
        end_events[CN.event_measure_slk] = end_events[measure_slk[1]]
        end_events[CN.event_type] = "end"
        events = pd.concat([end_events, start_events], axis="index").sort_values(
            by=CN.event_measure_true, kind="stable"
        )
        events[CN.event_measure_diff] = events[CN.event_measure_true] - events[CN.event_measure_true].shift(
            1, fill_value=events[CN.event_measure_true].iloc[0]
        )
        snapshots = _active_cross_section_snapshots(events, cross_section_categories)
        event_rows = [
            (*row, snapshot)
            for row, snapshot in zip(
                events[[CN.event_measure_true, CN.event_measure_slk, CN.event_measure_diff]].itertuples(
                    index=False, name=None
                ),
                snapshots,
            )
        ]
        merged_transitions = _merge_cross_section_transitions(event_rows)
        group_index_list = [group_index] if not isinstance(group_index, tuple) else group_index
        for cross_section_number, transition in enumerate(merged_transitions):
            true_from, true_to, slk_from, slk_to, snapshot = transition
            for child_name, child_data in snapshot:
                for original_index, overlap in child_data:
                    output_rows.append([
                        group_counter,
                        cross_section_number,
                        *group_index_list,
                        *child_name,
                        true_from,
                        true_to,
                        slk_from,
                        slk_to,
                        original_index,
                        overlap,
                    ])

    out_col_name_cross_section_number = output_columns[0]
    result: Any = pd.DataFrame(output_rows, columns=pd.Index([CN.group_number, *output_columns]))
    result.loc[:, out_col_name_cross_section_number] = (
        result.loc[:, out_col_name_cross_section_number]
        + result[[CN.group_number]].join(
            (result.groupby(CN.group_number)[out_col_name_cross_section_number].max() + 1)
            .cumsum()
            .shift(1, fill_value=0),
            on=CN.group_number,
        ).loc[:, out_col_name_cross_section_number]
    )
    return result.drop(columns=[CN.group_number])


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
