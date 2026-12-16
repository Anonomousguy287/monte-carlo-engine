
"""Central selection and dispatch for the Python and pybind11 backends.

Public simulation functions should call :func:`dispatch` after validating
arguments. A C++ adapter is supplied only when its argument and return
semantics match the public Python API; otherwise ``auto`` safely falls back
to Python and an explicit ``cpp`` request reports that no adapter exists.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

try:
    from ._cpp import _core as _cpp_core
    CPP_AVAILABLE = True
    CPP_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as exc:  # native extension is optional
    _cpp_core = None
    CPP_AVAILABLE = False
    CPP_IMPORT_ERROR = exc


def _validate_function_name(function_name: str) -> str:
    """Validate and return a native function name."""
    if not isinstance(function_name, str) or not function_name:
        raise ValueError("function_name must be a non-empty string")
    return function_name


def validate_backend(backend: str) -> str:
    """Validate and return a backend selection value."""
    if backend not in {"auto", "python", "cpp"}:
        raise ValueError("backend must be 'auto', 'python' or 'cpp'")
    return backend


def cpp_available() -> bool:
    """Return whether the native extension loaded successfully."""
    return bool(CPP_AVAILABLE and _cpp_core is not None)


def available_backends() -> tuple[str, ...]:
    """Return installed backends."""
    return ("python", "cpp") if cpp_available() else ("python",)


def cpp_function(function_name: str) -> Callable[..., Any] | None:
    """Return a native function if it is exported by the loaded extension."""
    function_name = _validate_function_name(function_name)

    if not cpp_available():
        return None

    function = getattr(_cpp_core, function_name, None)
    return function if callable(function) else None


def select_backend(
    function_name: str,
    backend: str = "auto",
    python_function: Callable[..., Any] | None = None,
) -> tuple[Callable[..., Any], str]:
    """Select a raw implementation by exported native function name.

    This is a lower-level selector. Public simulation APIs should generally
    use dispatch() so they can supply a compatible native adapter.
    """
    function_name = _validate_function_name(function_name)
    validate_backend(backend)

    native = cpp_function(function_name)

    if backend == "cpp":
        if not cpp_available():
            raise RuntimeError(
                "The C++ backend is unavailable. "
                "Build and install the native extension first."
            ) from CPP_IMPORT_ERROR

        if native is None:
            raise NotImplementedError(
                f"No C++ implementation is available for '{function_name}'."
            )

        return native, "cpp"

    if backend == "python":
        if python_function is None:
            raise NotImplementedError(
                f"No Python implementation was supplied for '{function_name}'."
            )
        return python_function, "python"

    if native is not None:
        return native, "cpp"

    if python_function is not None:
        return python_function, "python"

    raise NotImplementedError(
        f"No available implementation was found for '{function_name}'."
    )


def dispatch(
    function_name: str,
    *,
    backend: str = "auto",
    python_call: Callable[[], Any],
    cpp_call: Callable[[], Any] | None = None,
) -> Any:
    """Run a validated call using a compatible native adapter when present.

    ``cpp_call`` is an adapter closure, not the raw pybind function. This
    keeps NumPy RNGs, shapes, dataclasses and Python callbacks at the public
    API boundary instead of pretending their signatures are interchangeable.
    """
    function_name = _validate_function_name(function_name)
    validate_backend(backend)

    if backend == "python":
        return python_call()

    native_exists = cpp_function(function_name) is not None

    if backend == "cpp":
        if not cpp_available():
            raise RuntimeError(
                "The C++ backend is unavailable. "
                "Build and install the native extension first."
            ) from CPP_IMPORT_ERROR

        if not native_exists or cpp_call is None:
            raise NotImplementedError(
                f"'{function_name}' has no compatible adapter for this Python API."
            )

        return cpp_call()

    if native_exists and cpp_call is not None:
        return cpp_call()

    return python_call()
