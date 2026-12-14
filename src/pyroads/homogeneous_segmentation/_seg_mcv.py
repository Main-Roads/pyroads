"""
Implementation of the 'Minimum Coefficient of Variation' (MCV) homogeneous segmentation algorithm.
"""
from typing import Any, Optional
import pandas as pd
from ._iterative_bisection import segment_ids_by_iterative_bisection
from ._cumulative_p import cumulative_p


def segment_ids_to_minimize_coefficient_of_variation(
        data                         : Any,
        measure                      : tuple[str, str],
        variable_column_names        : list[str],
        allowed_segment_length_range : Any = None,
        n_jobs: Optional[int] = None,
    ) -> pd.Series:
    """
    Homogeneous segmentation function for continuous variables, aiming to 'Minimise Coefficient of Variation' (MCV)
    within selected segments.
    """

    return segment_ids_by_iterative_bisection(
        data,
        measure,
        variable_column_names,
        allowed_segment_length_range,
        cumulative_split_statistic=cumulative_p,
        n_jobs=n_jobs,
        goal="min",
    )
