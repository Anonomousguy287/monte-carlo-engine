from __future__ import annotations

from collections.abc import Callable
from typing import Any


try:
    from ._cpp import _core as _cpp_core
    CPP_AVAILABLE = True
    CPP_IMPORT_ERROR: Exception | None = None

except (ImportError, OSError) as exc:
    _cpp_core = None
    CPP_AVAILABLE = False
    CPP_IMPORT_ERROR = exc


def cpp_available() -> bool:
    """Return whether the native C++ extension loaded successfully."""
    return CPP_AVAILABLE


def available_backends() -> tuple[str, ...]:
    """Return the backends currently available in this installation."""
    if CPP_AVAILABLE:
        return ("python", "cpp")

    return ("python",)


def select_backend(
    function_name: str,
    backend: str = "auto",
    python_function: Callable[..., Any] | None = None,
) -> tuple[Callable[..., Any], str]:
    """
    Select a Python or C++ implementation of a function.

    Parameters
    ----------
    function_name:
        Name of the corresponding function in the C++ extension.

    backend:
        "auto" prefers C++ when the function is available.
        "cpp" requires a native C++ implementation.
        "python" requires a Python implementation.

    python_function:
        Python implementation to use when the Python backend is selected.

    Returns
    -------
    tuple
        The selected callable and the name of the selected backend.
    """
    if backend not in {"auto", "python", "cpp"}:
        raise ValueError(
            "backend must be 'auto', 'python' or 'cpp'"
        )

    cpp_function = None

    if CPP_AVAILABLE and _cpp_core is not None:
        cpp_function = getattr(_cpp_core, function_name, None)

        if not callable(cpp_function):
            cpp_function = None

    if backend == "cpp":
        if not CPP_AVAILABLE:
            raise RuntimeError(
                "The C++ backend is unavailable. "
                "Build and install the native extension first."
            ) from CPP_IMPORT_ERROR

        if cpp_function is None:
            raise NotImplementedError(
                f"No C++ implementation is available for "
                f"'{function_name}'."
            )

        return cpp_function, "cpp"

    if backend == "python":
        if python_function is None:
            raise NotImplementedError(
                f"No Python implementation was supplied for "
                f"'{function_name}'."
            )

        return python_function, "python"

    if cpp_function is not None:
        return cpp_function, "cpp"

    if python_function is not None:
        return python_function, "python"

    raise NotImplementedError(
        f"No available implementation was found for "
        f"'{function_name}'."
    )