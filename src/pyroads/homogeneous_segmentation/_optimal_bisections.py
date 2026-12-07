import numpy as np
import numpy.typing as npt
from typing import Callable, Literal

from pyroads._backend import native
from ._cumulative_p import cumulative_p
from ._cumulative_q import cumulative_q

_goals = {"min": 0, "max": 1}


def optimal_bisections (
        variables:list[npt.NDArray[np.float64]],
        length:npt.NDArray[np.float64],
        minimum_segment_length:float,
        cumulative_split_statistic:Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
        goal:Literal["min", "max"] = "max"
    ) -> npt.NDArray[np.int64]:
    """
    Bisects the given data at either the minimum and maximum of the
    'cumulative_split_statistic' function, averaged over the variables.

    Split points closer than ``minimum_segment_length`` to either end are not
    considered. Every position where the mean statistic reaches the goal is
    returned, as in the original R implementation.

    Args:
        variables: One array of values per variable, each aligned with ``length``.
        length: The length of each row.
        minimum_segment_length: Minimum allowed length on either side of a split.
        cumulative_split_statistic: ``cumulative_p`` (MCV) or ``cumulative_q`` (SHS).
        goal: Whether to split at the minimum or the maximum of the statistic.

    Returns:
        The row positions at which to split.
    """
    if goal not in _goals:
        raise ValueError(f"goal must be one of {list(_goals)}")
    if cumulative_split_statistic is cumulative_p:
        statistic = 0
    elif cumulative_split_statistic is cumulative_q:
        statistic = 1
    else:
        raise ValueError("cumulative_split_statistic must be cumulative_p or cumulative_q")
    result = native.optimal_bisections_pq_full(
        np.ascontiguousarray(np.asarray(variables, dtype=np.float64)),
        np.ascontiguousarray(np.asarray(length, dtype=np.float64)),
        minimum_segment_length,
        statistic,
        _goals[goal],
    )
    return np.asarray(result, dtype=np.int64)
