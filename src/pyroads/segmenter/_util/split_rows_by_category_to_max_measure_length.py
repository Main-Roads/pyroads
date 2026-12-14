from typing import Any, List, Optional, Tuple
import pandas
import numpy as np

from pyroads import _edge, _threads
from pyroads._backend import native
from pyroads._dataframe import supports_pandas_and_polars
from . import _native_frames as frames
from .by_category import segment_by_categories_and_slk_true_discontinuities
from ._kernels import longest_overlap_positions_grouped
from .linspace_steps import linspace_steps_flat

def split_rows_by_category_to_max_segment_length(
    data:Any,
    measure_slk:Tuple[str,str],
    measure_true:Tuple[str,str],
    categories:List[str],
    max_segment_length:float,
    min_segment_length:float=0,
    n_jobs:Optional[int]=None,
) -> Any:
    """
    Split rows by category, then into segments of even length.
    The SLK of each segment will be at integer multiples of `max_segment_length`.

    Other columns of the dataframe are ignored.
    
    Each `segment_index` in the output will have only one distinct value for the columns `original_index_from` and `original_index_to`.

    Args:
        data (pandas.DataFrame):              data to be segmented
        measure_slk (tuple[str,str]):         column names of slk measure to segment by; eg ("slk_from", "slk_to")
        measure_true (tuple[str,str]):        column names of true measure to segment by; eg ("true_from", "true_to")
        categories (list[str]):               column names of categories to segment by; eg ["road", "cwy"]
        max_segment_length (float):           This is the target segment length. May not be achieved at the segment ends. Segments will be made at integer multiples of this value.
        n_jobs (int, optional):               Native threads; see `pyroads.set_num_threads`.
        min_segment_length (float, optional): Segments shorter than this will be merged with adjacent segments. Only happens to the first and last observation in each segment id. Default is Zero.
    Returns:
        pandas.DataFrame: indexed by (*categories, segment_index). For a Polars
        `data`, a Polars DataFrame with those levels as its first columns; value
        columns of rows that overlap no input row are null.
    """

    # check none of the slk columns are the same as true columns
    if set(measure_slk) & set(measure_true):
        raise ValueError(
            f"The columns selected in parameter `measure_slk` must all be different to those in `measure_true`; "
            f"Found {set(measure_slk) & set(measure_true)} in common."
            f" If you do not have true distance columns then you should duplicate the slk columns with new names before calling this function.")

    kind = frames.kind_of(data)
    keys = None
    if categories and all(frames.is_numeric(data, name) for name in (*measure_slk, *measure_true)):
        try:
            keys = frames.key_columns(kind, [data], categories, strict=True)[0]
        except TypeError:
            keys = None
    if keys is None or (kind == "pandas" and not data.index.is_unique):
        return _split_by_pandas(data, measure_slk, measure_true, categories, max_segment_length, min_segment_length)

    measures = frames.measure_columns(kind, data, [*measure_slk, *measure_true])
    segment_row, segment_id, counts, slk_from, slk_to, true_from, true_to, source = native.max_length_frame(
        frames.table(kind, [*keys, *measures]),
        len(keys),
        float(max_segment_length),
        float(min_segment_length),
        _threads.resolve(n_jobs),
    )
    index_columns = {*categories, *measure_slk, *measure_true}
    value_columns = [column for column in frames.column_names(data) if column not in index_columns]

    if kind == "polars":
        import polars as pl

        rows = pl.Series(np.repeat(segment_row, counts)).cast(pl.get_index_type())
        columns: dict[str, Any] = {category: data[category].gather(rows) for category in categories}
        del rows
        columns["segment_index"] = np.repeat(segment_id.astype(np.int64), counts)
        columns[measure_slk[0]] = slk_from
        columns[measure_slk[1]] = slk_to
        columns[measure_true[0]] = true_from
        columns[measure_true[1]] = true_to
        result = pl.DataFrame(columns)
        if value_columns:
            positions = pl.Series(_edge.masked_codes(source)).cast(pl.get_index_type())
            result = result.hstack([data[name].gather(positions) for name in value_columns])
        return result

    # Index levels go through Python scalars, as earlier versions did. The
    # index is built per segment and repeated, which gives the same levels.
    used = counts > 0
    index_levels = [np.asarray(data[category].iloc[segment_row[used]].tolist()) for category in categories]
    index_levels.append(np.asarray(segment_id[used].tolist()))
    index = pandas.MultiIndex.from_arrays(arrays=index_levels, names=[*categories, "segment_index"])
    del index_levels
    result = pandas.DataFrame(
        dict(enumerate([slk_from, slk_to, true_from, true_to])),
        index=index.repeat(counts[used]),
        copy=False,
    )
    result.columns = pandas.Index([*measure_slk, *measure_true])
    if not value_columns:
        return result
    # Rows that overlap no input row (-1) get missing values, as a left join would give.
    values = data[value_columns].set_axis(pandas.RangeIndex(len(data))).reindex(source)
    return pandas.concat([result, values.set_axis(result.index)], axis=1)


def _split_by_pandas(
    data: Any,
    measure_slk: Tuple[str, str],
    measure_true: Tuple[str, str],
    categories: List[str],
    max_segment_length: float,
    min_segment_length: float = 0,
) -> Any:
    """The pandas implementation, kept for inputs the native call does not
    take: no categories, values pandas cannot sort, non-numeric measures, a
    duplicated index."""
    if not isinstance(data, pandas.DataFrame):
        return _split_by_pandas_polars(
            data, measure_slk, measure_true, categories, max_segment_length, min_segment_length
        )
    # segment_index is like the "network_element" field in the imaginary geometry table
    segment_index    = segment_by_categories_and_slk_true_discontinuities(
        data         = data,
        measure_slk  = measure_slk,
        measure_true = measure_true,
        categories   = categories
    )

    # This copy would not be necessary, except the user may pass in a heavily filtered view
    # then, when we try assign stuff to this frame we will get errors.
    data = data.copy()

    data["__segment_index"] = segment_index

    data["__original_order"] = np.arange(len(data)).astype(np.int64)
    data = data.sort_values(by=[*categories, "__segment_index"])
    data["__sorted_order"  ] = np.arange(len(data)).astype(np.int64)

    # the following table is an intermediate result;
    # each row represents a single "segment" of the network, as determined by the behaviour of the 
    # segment_by_categories_and_slk_true_discontinuities function. Please see that function's docstring for more details.
    # each row in the following table will be expanded into a continuous chunk of evenly spaced observations in the output table.
    new_index_summary = (
        data
        .groupby([*categories, "__segment_index"])
        .aggregate({
            measure_slk[0]: "min",
            measure_slk[1]: "max",
            measure_true[0]: "min",
            measure_true[1]: "max",
            "__sorted_order": ["min","max"],
        })
    )

    summary_columns = [new_index_summary.iloc[:, position].to_numpy() for position in range(6)]
    slk_from, slk_to, true_from, true_to = (
        np.asarray(column, dtype=np.float64) for column in summary_columns[:4]
    )
    sorted_index_from, sorted_index_to = summary_columns[4:]
    # If the slk spacing is the same as the true spacing, the SLKs land on
    # round multiples of the spacing; otherwise the true measures do.
    use_slk = (slk_from - slk_to) == (true_from - true_to)
    steps, step_offsets = linspace_steps_flat(
        measure_from=np.where(use_slk, slk_from, true_from),
        measure_to=np.where(use_slk, slk_to, true_to),
        multiples=max_segment_length,
        minimum_length=min_segment_length,
    )

    # Expand each summary row into one output row per step interval
    # (like `DataFrame.reindex` with `Index.repeat`).
    counts = np.maximum(np.diff(step_offsets) - 1, 0)
    row = np.repeat(np.arange(len(counts)), counts)
    first_step = np.repeat(step_offsets[:-1] - (np.cumsum(counts) - counts), counts) + np.arange(counts.sum())
    use_slk = ((slk_to - slk_from) == (true_to - true_from))[row]
    slk_from, slk_to, true_from, true_to = slk_from[row], slk_to[row], true_from[row], true_to[row]

    def rescale(step, from_a, to_a, from_b, to_b):
        return np.round((step - from_a) / (to_a - from_a) * (to_b - from_b) + from_b, 3)

    measures = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for step in (steps[first_step], steps[first_step + 1]):
            measures.append((
                np.where(use_slk, step, rescale(step, true_from, true_to, slk_from, slk_to)),
                np.where(use_slk, rescale(step, slk_from, slk_to, true_from, true_to), step),
            ))
    (new_slk_from, new_true_from), (new_slk_to, new_true_to) = measures

    # Build each index level separately so numpy does not coerce them all to
    # one type. Levels go through Python scalars, as earlier versions did.
    index_levels = [
        np.repeat(np.asarray(new_index_summary.index.get_level_values(level).tolist()), counts)
        for level in range(new_index_summary.index.nlevels)
    ]

    # build the result dataframe
    # contains index / columns that look like
    # (*categories, segment_index) / (slk_from, slk_to, true_from, true_to)
    result = pandas.DataFrame(
        np.column_stack([new_slk_from, new_slk_to, new_true_from, new_true_to]),
        index=pandas.MultiIndex.from_arrays(
            arrays = index_levels,
            names  = [*categories, "segment_index"]
        ),
        columns    = pandas.Index([*measure_slk, *measure_true]),
    )
    # Original row positions (u4 allows up to 4,294,967,295 rows) are added
    # separately so they are not converted to floats.
    result["__sorted_index_from"] = np.repeat(sorted_index_from, counts).astype("u4")
    result["__sorted_index_to"] = np.repeat(sorted_index_to, counts).astype("u4")

    # NOTE: `segment_index` created above is like the "network_element" field in the imaginary geometry table.
    #        Perhaps it should be renamed "chunk index" or "group index" or "segment_grouping_id"?
    
    # recombine the result (which is now basically just a giant MultiIndex)
    # with original data columns that got left behind
    
    # TODO: warning; will fail if data has complex index?
    recombination_index = _recombine_segmentation_index(
        segmentation   = result,
        original_data  = data,
        measure        = measure_true,
        grouping_id    = "segment_index",
        grouping_range = ("__sorted_index_from", "__sorted_index_to")
    )
    
    # get a list of column names that are not part of the index we built
    index_columns = {*categories, *measure_slk, *measure_true}
    value_columns = [column for column in data.columns if column not in index_columns]

    result: Any = (
        result
        .join(
            data[value_columns],
            how="left",
            on=recombination_index
        )
        .drop(columns=[
            "__sorted_index_from",
            "__sorted_index_to",
            "__sorted_order",
            "__original_order",
            "__segment_index",
            "key_0",
        ], errors="ignore")
    )

    return result



_split_by_pandas_polars = supports_pandas_and_polars(
    _split_by_pandas,
    computed=lambda arguments: [*arguments["measure_slk"], *arguments["measure_true"]],
)


def _recombine_segmentation_index(
        segmentation:pandas.DataFrame,
        original_data:pandas.DataFrame,
        measure:Tuple[str,str],
        grouping_id:str,
        grouping_range:Tuple[str,str],
    ) -> pandas.Series:
    """
    For each observation in `segmentation` finds the matching
    integer index in the `original_data` based on the columns
    named measure[0] and measure[1]. The longest overlapping
    segment will be returned, regardless of whether the values
    in `original_data` are missing.

    Args:
        segmentation (pandas.DataFrame):
        original_data (pandas.DataFrame):
        measure (tuple[str,str]): Typically used with ("true_from", "true_to")
        grouping_id (str): Column name that groups observation in `segmentation` into continuous chunks.
            Each chunk corresponds to an unbroken linestring element in the imaginary geometry table.
        grouping_range (tuple[str,str]): The name of the two columns in the `segmentation` which identify
            the start index and end index of the `original_data` which the observation in `segmentation`
            may overlap. Typically `("__sorted_index_from", "__sorted_index_to")`.
    Returns:
        pandas.Series: The row label / index of the observation in `original_data`
                       that matches the observation in `segmentation`.
    """

    if grouping_id in segmentation.columns:
        group_values = segmentation[grouping_id].to_numpy()
    else:
        group_values = segmentation.index.get_level_values(grouping_id).to_numpy()

    if len(group_values) == 0:
        return pandas.Series(index=segmentation.index, dtype=original_data.index.dtype)

    group_boundaries = np.flatnonzero(group_values[1:] != group_values[:-1]) + 1
    group_starts = np.r_[0, group_boundaries]
    selected_positions = np.full(len(segmentation), -1, dtype=np.int64)

    output_from = segmentation[measure[0]].to_numpy(dtype=np.float64)
    output_to = segmentation[measure[1]].to_numpy(dtype=np.float64)
    source_from_all = original_data[measure[0]].to_numpy(dtype=np.float64)
    source_to_all = original_data[measure[1]].to_numpy(dtype=np.float64)

    # Clamp like slicing would, since ranges may run past the last row.
    source_count = len(source_from_all)
    source_starts = np.clip(segmentation[grouping_range[0]].to_numpy()[group_starts].astype(np.int64), 0, source_count)
    source_ends = np.clip(segmentation[grouping_range[1]].to_numpy()[group_starts].astype(np.int64) + 1, source_starts, source_count)
    selected_positions[:] = longest_overlap_positions_grouped(
        output_from,
        output_to,
        np.r_[group_starts, len(group_values)].astype(np.int64),
        source_from_all,
        source_to_all,
        source_starts,
        source_ends,
    )

    source_labels = original_data.index.to_numpy()
    if np.any(selected_positions < 0):
        selected = np.empty(len(selected_positions), dtype=object)
        selected[:] = np.nan
        valid = selected_positions >= 0
        selected[valid] = source_labels[selected_positions[valid]]
    else:
        selected = source_labels[selected_positions]

    return pandas.Series(selected, index=segmentation.index)
