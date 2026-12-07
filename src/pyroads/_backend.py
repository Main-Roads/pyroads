from typing import Literal

try:
    import pyroads._native as native
except ImportError as error:  # pragma: no cover - depends on the installation
    raise ImportError(
        "The pyroads Rust extension (pyroads._native) could not be imported. Install the release "
        "wheel for your platform (Windows x64, Linux x86_64 or Linux aarch64), or build pyroads "
        "from source with a Rust toolchain. See the README for instructions."
    ) from error


Backend = Literal["rust"]


def backend() -> Backend:
    """Return the active numeric backend; pyroads always runs its Rust kernels."""
    return "rust"


__backend__: Backend = backend()

__all__ = ["Backend", "backend", "native", "__backend__"]


_fallback_announced = False


def announce_fallback() -> None:
    """Warn once that a Python fallback kernel ran (used by the merge module only)."""
    import warnings

    global _fallback_announced
    if _fallback_announced:
        return
    _fallback_announced = True
    warnings.warn("A Python fallback kernel ran instead of the Rust extension.", RuntimeWarning, stacklevel=3)
