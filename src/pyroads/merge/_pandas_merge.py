"""Interval merge for pandas frames: one native call for every join group."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from . import _native_merge
from . import _validation as validation
from ._codes import AGG_FIRST, AGG_INDEX_OF_MAX, AGG_INDEX_OF_MIN, AGG_KEEP_LONGEST, labels_at_positions, native_original_indices


def merge_pandas(
    target: pd.DataFrame,
    data: pd.DataFrame,
    join_left: List[str],
    column_actions: List[Any],
    from_to: Tuple[str, str],
    verbose: bool = False,
    n_jobs: Optional[int] = None,
) -> pd.DataFrame:
    """Merge ``data`` onto ``target`` for pandas inputs; see :func:`pyroads.merge.on_slk_intervals`."""
    start_time = time.perf_counter()
    slk_from, slk_to = from_to

    if not isinstance(join_left, list):
        raise TypeError("`join_left` must be a list of column names.")
    target = validation.ensure_dataframe("target", target)
    data = validation.ensure_dataframe("data", data)
    validation.ensure_simple_index("target", target)
    validation.ensure_simple_index("data", data)
    validation.ensure_required_columns(target, data, join_left, from_to)
    validation.ensure_nonzero_lengths("target", target, slk_from, slk_to)
    validation.ensure_nonzero_lengths("data", data, slk_from, slk_to)
    validation.ensure_output_columns_available(target.columns, column_actions)
    validation.ensure_aggregation_column_types(data, column_actions)

    categorical_actions = []
    numeric_actions = []
    for action in column_actions:
        if action.aggregation.type.value == AGG_KEEP_LONGEST and not pd.api.types.is_numeric_dtype(data[action.column_name]):
            categorical_actions.append(action)
        else:
            numeric_actions.append(action)

    original_indices = index_labels = None
    if any(a.aggregation.type.value in (AGG_FIRST, AGG_INDEX_OF_MAX, AGG_INDEX_OF_MIN) for a in numeric_actions):
        original_indices, index_labels = native_original_indices(data.index)
    numeric_results, categorical_results, total_groups = _native_merge.merge(
        "pandas", target, data, join_left, from_to, numeric_actions, categorical_actions, original_indices, n_jobs
    )
    if verbose:
        print(
            f"[pyroads.merge] Merging {len(column_actions)} action(s) over "
            f"{total_groups} group(s), {len(target)} target rows, {len(data)} data rows"
        )

    output_data: Dict[str, Any] = {}
    for action, values in zip(numeric_actions, numeric_results):
        if index_labels is not None and action.aggregation.type.value in (AGG_INDEX_OF_MAX, AGG_INDEX_OF_MIN):
            values = labels_at_positions(index_labels, values)
        output_data[action.rename] = values
    for action, values in zip(categorical_actions, categorical_results):
        output_data[action.rename] = values

    copy_on_write = int(pd.__version__.split(".")[0]) >= 3
    # Batch inserts on pandas 3. Concat can discard attrs or coerce an
    # explicit object column index, so preserve the original path for those.
    if copy_on_write and len(column_actions) > 1 and isinstance(target.columns.dtype, pd.StringDtype) and not target.attrs:
        additions = pd.DataFrame(
            {action.rename: output_data[action.rename] for action in column_actions}, index=target.index, copy=False
        )
        additions.columns.name = target.columns.name
        result = pd.concat([target, additions], axis=1)
    else:
        result = target.copy(deep=not copy_on_write)
        for action in column_actions:
            result[action.rename] = pd.Series(output_data[action.rename], index=target.index, copy=False)

    elapsed = time.perf_counter() - start_time
    if verbose:
        print(f"[pyroads.merge] Merge completed in {elapsed:.2f}s")

    from .merge import _emit_performance_event

    try:
        _emit_performance_event(
            "on_slk_intervals",
            duration=elapsed,
            groups=float(total_groups),
            actions=float(len(column_actions)),
            rows=float(len(target)),
        )
    except Exception:
        pass  # A failing performance callback must not fail the merge.
    return result
