"""
This is a private module containing the implementation of the cumulative `Q statistic`
which supports Spatial Heterogeneity-based Segmentation (SHS) method.
"""
import numpy as np
import numpy.typing as npt

from pyroads._backend import native


def cumulative_q (data:npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """ Computes the cumulative Q-statistic for each potential split index in an array.

    The Q-statistic is a measure that quantifies the importance of each variable by
    comparing the variance of the target variable across different spatial regions
    against the overall variance in the entire study area. It is used to identify
    optimal segmentation points in the dataset where the variance within segments is
    minimized, and the variance between segments is maximized.

    Formula:

    ```
    Q = 1 - Σ(N_v,j * σ_v,j^2) / (N_v * σ_v^2)
    ```

    Where:

    - `N_v` and `σ_v^2` are the number and population variance of observations within the whole study area.
    - `N_v,j` and `σ_v,j^2` are the number and population variance of observations within the j-th sub-region.
    - `M` is the total number of sub-regions.

    Args:
        data (npt.ArrayLike): An array-like object containing the data points for which the Q values are to be computed.

    Returns:
        npt.ArrayLike: An array of the same length as 'data', containing the computed Q values for each potential split
        point.
    """

    return native.cumulative_q(np.ascontiguousarray(data, dtype=np.float64))
