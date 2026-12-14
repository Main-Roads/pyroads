"""
Implementation of the Spatial Heterogeneity-based Segmentation (SHS).
"""

from typing import Any, Optional
import pandas as pd
from ._iterative_bisection import segment_ids_by_iterative_bisection
from ._cumulative_q import cumulative_q


def segment_ids_to_maximize_spatial_heterogeneity(
        data:Any,
        measure:tuple[str, str],
        variable_column_names:list[str],
        allowed_segment_length_range:Any = None,
        n_jobs: Optional[int] = None,
    )->pd.Series:
    """
    Homogeneous segmentation function for continuous variables sing the Spatial Heterogeneity Segmentation (SHS) method.
    
    - This method aims to maximise the variance between segments.
    - segments are split iteratively until the maximum segment length is less than the maximum allowed segment length.
    - the segmentation is stopped when the minimum segment length is less than the minimum allowed segment length.

    Args:
        data (DataFrame): DataFrame to be modified
        measure (tuple[str,str]): Names of column indicating start SLK (linear / spatial measure).
        eg ("slk_from", "slk_to")
        variables (list[str]): A list of column names referring to the continuous numeric variables to be used by the
        segmentation method. eg ["roughness","deflection"]
        allowed_segment_length_range (Optional[tuple[float,float]]):  Maximum and minimum segment lengths.
            Note that rows will not be split if they are already larger than the minimum. 
            If nothing is provided then the min length of existing segments will be used as minimum
            and the sum of all segment lengths will be used as the maximum.
            This function only groups rows by adding the index column "seg.id"
        
    Returns:
        The a series containing the integer segment ids. THe series has the the same index as the original DataFrame.
    """

    return segment_ids_by_iterative_bisection(
        data,
        measure,
        variable_column_names,
        allowed_segment_length_range,
        cumulative_split_statistic=cumulative_q,
        n_jobs=n_jobs,
        goal="max",
    )
