from importlib.metadata import PackageNotFoundError, version

from ._backend import __backend__, backend
from ._threads import get_num_threads, set_num_threads


try:
	__version__ = version("pyroads")
except PackageNotFoundError:  # pragma: no cover - during local editing
	__version__ = "0.10.0"


__all__ = ["__backend__", "__version__", "backend", "get_num_threads", "set_num_threads"]
