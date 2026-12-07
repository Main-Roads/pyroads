"""
This is a private module containing the implementation of the cumulative `P statistic`
which supports the Minimise Coefficient of Variation (MCV) method.
"""
import numpy as np
import numpy.typing as npt

from pyroads._backend import native


def cumulative_p(data:npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """ Computes the cumulative P-statistic for each potential split index in an array.
    """
    return native.cumulative_p(np.ascontiguousarray(data, dtype=np.float64))
