"""How many threads the native code uses."""

from __future__ import annotations

import numbers
from typing import Optional

from pyroads._backend import native

# 0 means the global pool: RAYON_NUM_THREADS, or the number of CPUs.
_default = 0


def _checked(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ValueError(f"`{name}` must be a positive integer.")
    return int(value)


def set_num_threads(n: Optional[int]) -> None:
    """Run native work on ``n`` threads by default, for every pyroads call in this process.

    ``None`` restores the default: ``RAYON_NUM_THREADS``, or the number of
    CPUs. An ``n_jobs=`` argument still overrides it for one call.
    """
    global _default
    _default = 0 if n is None else _checked(n, "n")


def get_num_threads() -> int:
    """The number of threads native work runs on by default."""
    return _default or native.global_num_threads()


def resolve(n_jobs: Optional[int]) -> int:
    """The thread count to pass to a native call (0 for the global pool)."""
    return _default if n_jobs is None else _checked(n_jobs, "n_jobs")
