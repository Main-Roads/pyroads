"""Public package interface for pyroads.merge.

Exposes the primary merge helpers and aggregation utilities so callers can
import them directly from :mod:`pyroads.merge` instead of navigating the
internal module layout.
"""

from .merge import (  # noqa: F401 - re-exported for convenience
    Action,
    Aggregation,
    configure_performance_logger,
    is_numba_available,
    on_slk_intervals,
    on_slk_intervals_auto,
    on_slk_intervals_fallback,
    on_slk_intervals_numba,
    on_slk_intervals_optimized,
)
from ._polars_merge import is_polars_available, on_slk_intervals_polars  # noqa: F401

# The merge tools are versioned with the pyroads package.
from pyroads import __version__ as __version__

__all__ = [
    "Action",
    "Aggregation",
    "configure_performance_logger",
    "is_numba_available",
    "is_polars_available",
    "on_slk_intervals",
    "on_slk_intervals_auto",
    "on_slk_intervals_fallback",
    "on_slk_intervals_numba",
    "on_slk_intervals_optimized",
    "on_slk_intervals_polars",
    "__version__",
]
