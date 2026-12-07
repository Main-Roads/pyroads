from ._util.by_category import (
    segment_by_categories_and_slk_discontinuities,
    segment_by_categories_and_slk_true_discontinuities,
)
from ._util.linspace_steps import linspace_steps
from ._util.split_rows_by_category_to_max_measure_length import (
    split_rows_by_category_to_max_segment_length,
)
from ._util.fetch_road_network_info import fetch_road_network_info
from ._util.split_rows_by_segmentation import split_rows_by_segmentation
from ._util.cross_sections.cross_sections import cross_sections, cross_sections_normalised
from ._util.check_segmentation import (
    check_linear_index,
    check_linear_index_is_ordered_and_disjoint,
    check_monotonically_increasing_segments,
    check_no_reversed_segments,
)
from .._dataframe import supports_pandas_and_polars

segment_by_categories_and_slk_discontinuities = supports_pandas_and_polars(
    segment_by_categories_and_slk_discontinuities, rows_of="data"
)
segment_by_categories_and_slk_true_discontinuities = supports_pandas_and_polars(
    segment_by_categories_and_slk_true_discontinuities, rows_of="data"
)
split_rows_by_category_to_max_segment_length = supports_pandas_and_polars(
    split_rows_by_category_to_max_segment_length,
    computed=lambda arguments: [*arguments["measure_slk"], *arguments["measure_true"]],
)
split_rows_by_segmentation = supports_pandas_and_polars(
    split_rows_by_segmentation,
    missing=lambda arguments: [arguments["name_original_index"], arguments["name_additional_index"]],
    computed=lambda arguments: [*arguments["measure_slk"], *arguments["measure_true"]],
)
cross_sections = supports_pandas_and_polars(cross_sections)
cross_sections_normalised = supports_pandas_and_polars(cross_sections_normalised)
check_linear_index = supports_pandas_and_polars(check_linear_index)
check_linear_index_is_ordered_and_disjoint = supports_pandas_and_polars(
    check_linear_index_is_ordered_and_disjoint
)
check_monotonically_increasing_segments = supports_pandas_and_polars(
    check_monotonically_increasing_segments
)
check_no_reversed_segments = supports_pandas_and_polars(check_no_reversed_segments)

__all__ = [
    "segment_by_categories_and_slk_discontinuities",
    "segment_by_categories_and_slk_true_discontinuities",
    "linspace_steps",
    "split_rows_by_category_to_max_segment_length",
    "fetch_road_network_info",
    "split_rows_by_segmentation",
    "cross_sections",
    "cross_sections_normalised",
    "check_linear_index",
    "check_linear_index_is_ordered_and_disjoint",
    "check_monotonically_increasing_segments",
    "check_no_reversed_segments",
]
