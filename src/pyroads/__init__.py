from ._backend import __backend__, backend
from ._threads import get_num_threads, set_num_threads


__version__: str


def __getattr__(name: str) -> str:
	"""Read distribution metadata only when the version is requested."""
	if name != "__version__":
		raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
	from importlib.metadata import PackageNotFoundError, version

	global __version__
	try:
		__version__ = version("pyroads")
	except PackageNotFoundError:  # pragma: no cover - during local editing
		__version__ = "0.10.0"
	return __version__


def __dir__() -> list[str]:
	return sorted(set(globals()) | {"__version__"})


__all__ = ["__backend__", "__version__", "backend", "get_num_threads", "set_num_threads"]
