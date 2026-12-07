"""Interval merge for pandas frames: one native call for every join group."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import _grouped
from . import _validation as validation
from ._codes import AGG_INDEX_OF_MAX, AGG_INDEX_OF_MIN, AGG_KEEP_LONGEST, agg_type_code, labels_at_positions, native_original_indices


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

    target_ids, data_ids = _grouped.pandas_group_ids(target, data, join_left)
    total_groups = int(np.count_nonzero(np.bincount(target_ids[target_ids >= 0])))
    if verbose:
        print(
            f"[pyroads.merge] Merging {len(column_actions)} action(s) over "
            f"{total_groups} group(s), {len(target)} target rows, {len(data)} data rows"
        )

    factorized = {
        column_name: _grouped.factorize(data[column_name])
        for column_name in dict.fromkeys(action.column_name for action in categorical_actions)
    }
    agg_codes = [agg_type_code(action.aggregation) for action in numeric_actions]
    original_indices, index_labels = native_original_indices(data.index)
    numeric_results, categorical_results = _grouped.merge_groups(
        target_ids,
        target[slk_from].to_numpy(dtype=np.float64),
        target[slk_to].to_numpy(dtype=np.float64),
        data_ids,
        data[slk_from].to_numpy(dtype=np.float64),
        data[slk_to].to_numpy(dtype=np.float64),
        original_indices,
        numeric_values=[data[action.column_name].to_numpy(dtype=np.float64) for action in numeric_actions],
        agg_types=[agg_type for agg_type, _ in agg_codes],
        percentiles=[percentile for _, percentile in agg_codes],
        category_codes=[factorized[action.column_name][0] for action in categorical_actions],
        n_threads=n_jobs or 0,
    )

    output_data: Dict[str, Any] = {}
    for action, values in zip(numeric_actions, numeric_results):
        if index_labels is not None and action.aggregation.type.value in (AGG_INDEX_OF_MAX, AGG_INDEX_OF_MIN):
            values = labels_at_positions(index_labels, values)
        output_data[action.rename] = values
    for action, codes in zip(categorical_actions, categorical_results):
        output_data[action.rename] = _grouped.decode(codes, factorized[action.column_name][1])

    result = target.copy()
    for action in column_actions:
        result[action.rename] = pd.Series(output_data[action.rename], index=target.index)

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
