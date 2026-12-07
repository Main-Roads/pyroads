"""Thin wrappers over the native segmenter kernels."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from pyroads._backend import native


def longest_overlap_positions_grouped(
    output_from: npt.NDArray[np.float64],
    output_to: npt.NDArray[np.float64],
    output_offsets: npt.NDArray[np.int64],
    source_from: npt.NDArray[np.float64],
    source_to: npt.NDArray[np.float64],
    source_starts: npt.NDArray[np.int64],
    source_ends: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """Select longest overlaps for many groups in one call.

    Group ``g`` matches outputs ``output_offsets[g]:output_offsets[g + 1]``
    against sources ``source_starts[g]:source_ends[g]``. Returns absolute
    source positions, or -1 where nothing overlaps.
    """
    return np.asarray(native.longest_overlap_positions_grouped(
        np.ascontiguousarray(output_from, dtype=np.float64),
        np.ascontiguousarray(output_to, dtype=np.float64),
        np.ascontiguousarray(output_offsets, dtype=np.int64),
        np.ascontiguousarray(source_from, dtype=np.float64),
        np.ascontiguousarray(source_to, dtype=np.float64),
        np.ascontiguousarray(source_starts, dtype=np.int64),
        np.ascontiguousarray(source_ends, dtype=np.int64),
    ))


def overlay_events_batch(
    event_measure_true: npt.NDArray[np.float64],
    event_measure_slk: npt.NDArray[np.float64],
    event_type: npt.NDArray[np.int64],
    event_df_num: npt.NDArray[np.int64],
    event_original_index: npt.NDArray[np.int64],
    group_offsets: npt.NDArray[np.int64],
) -> Any:
    """Sweep sorted segmentation-overlay events for every group.

    Group ``g`` is ``group_offsets[g]:group_offsets[g + 1]``. Returns the six
    result arrays for all groups concatenated, plus row offsets per group.
    """
    return native.overlay_events_batch(
        np.ascontiguousarray(event_measure_true, dtype=np.float64),
        np.ascontiguousarray(event_measure_slk, dtype=np.float64),
        np.ascontiguousarray(event_type, dtype=np.int64),
        np.ascontiguousarray(event_df_num, dtype=np.int64),
        np.ascontiguousarray(event_original_index, dtype=np.int64),
        np.ascontiguousarray(group_offsets, dtype=np.int64),
    )
