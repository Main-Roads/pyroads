"""Numba kernels that import Numba only when one is first called.

The Rust extension covers the default code paths, so most sessions never run
a Numba kernel, and importing Numba up front costs about 0.1s.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
import threading
from typing import Any, Callable

NUMBA_AVAILABLE = importlib.util.find_spec("numba") is not None


class LazyNumba:
    """Collects the ``@njit`` functions of one module and compiles them on first use.

    Kernels call each other through module globals, which Numba resolves at
    compile time, so every collected function is replaced by its Numba
    dispatcher in the module (along with ``prange``) before any is compiled.
    """

    def __init__(self, module_name: str):
        self._module_name = module_name
        self._functions: list[tuple[Callable[..., Any], dict[str, Any]]] = []
        self._dispatchers: dict[str, Any] | None = None
        self._lock = threading.Lock()

    def njit(self, **options: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
            self._functions.append((function, options))

            @functools.wraps(function)
            def call(*args: Any, **kwargs: Any) -> Any:
                return self._load()[function.__name__](*args, **kwargs)

            return call

        return decorate

    def _load(self) -> dict[str, Any]:
        with self._lock:
            if self._dispatchers is None:
                import numba

                module = sys.modules[self._module_name]
                if hasattr(module, "prange"):
                    setattr(module, "prange", numba.prange)
                dispatchers = {
                    function.__name__: numba.njit(**options)(function)
                    for function, options in self._functions
                }
                for name, dispatcher in dispatchers.items():
                    setattr(module, name, dispatcher)
                self._dispatchers = dispatchers
            return self._dispatchers
