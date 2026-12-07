"""Public package interface for pyroads.merge."""

from .merge import (  # noqa: F401 - re-exported for convenience
    Action,
    Aggregation,
    configure_performance_logger,
    on_slk_intervals,
)

# The merge tools are versioned with the pyroads package.
from pyroads import __version__ as __version__

__all__ = [
    "Action",
    "Aggregation",
    "configure_performance_logger",
    "on_slk_intervals",
    "__version__",
]
