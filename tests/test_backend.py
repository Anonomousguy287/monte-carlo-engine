"""Unit tests for backend selection in montecarlo._backend.

These tests isolate the selector from the compiled extension by replacing
its native module with small fakes. They do not require a working C++ build.
"""

from types import SimpleNamespace

import pytest

from montecarlo import _backend


def _fake_cpp(monkeypatch, **functions):
    """Make the selector believe a fake native extension is available."""
    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(_backend, "_cpp_core", SimpleNamespace(**functions))


def test_cpp_available_reports_boolean_status():
    assert isinstance(_backend.cpp_available(), bool)


def test_available_backends_always_includes_python():
    assert "python" in _backend.available_backends()


def test_python_backend_selects_python_function():
    def python_function(values):
        return sum(values) / len(values)

    function, selected = _backend.select_backend(
        "estimate_mean", backend="python", python_function=python_function
    )

    assert selected == "python"
    assert function([2.0, 4.0, 6.0]) == 4.0


def test_python_backend_does_not_require_cpp_extension(monkeypatch):
    monkeypatch.setattr(_backend, "CPP_AVAILABLE", False)
    monkeypatch.setattr(_backend, "_cpp_core", None)

    function, selected = _backend.select_backend(
        "example", backend="python", python_function=lambda: "python"
    )

    assert selected == "python"
    assert function() == "python"


def test_rejects_unknown_backend():
    with pytest.raises(ValueError):
        _backend.select_backend("estimate_mean", backend="gpu")


def test_auto_prefers_available_cpp_function(monkeypatch):
    def cpp_function(values):
        return 123.0

    _fake_cpp(monkeypatch, estimate_mean=cpp_function)

    function, selected = _backend.select_backend(
        "estimate_mean",
        backend="auto",
        python_function=lambda values: 4.0,
    )

    assert selected == "cpp"
    assert function([1.0, 2.0]) == 123.0


def test_auto_falls_back_when_cpp_function_is_missing(monkeypatch):
    _fake_cpp(monkeypatch)

    function, selected = _backend.select_backend(
        "estimate_mean",
        backend="auto",
        python_function=lambda values: 4.0,
    )

    assert selected == "python"
    assert function([1.0, 2.0]) == 4.0


def test_auto_falls_back_when_extension_is_unavailable(monkeypatch):
    monkeypatch.setattr(_backend, "CPP_AVAILABLE", False)
    monkeypatch.setattr(_backend, "_cpp_core", None)

    function, selected = _backend.select_backend(
        "estimate_mean",
        backend="auto",
        python_function=lambda values: sum(values) / len(values),
    )

    assert selected == "python"
    assert function([2.0, 4.0, 6.0]) == 4.0


def test_cpp_request_fails_when_extension_is_unavailable(monkeypatch):
    monkeypatch.setattr(_backend, "CPP_AVAILABLE", False)
    monkeypatch.setattr(_backend, "_cpp_core", None)

    with pytest.raises(RuntimeError, match=r"C\+\+ backend is unavailable"):
        _backend.select_backend(
            "estimate_mean",
            backend="cpp",
            python_function=lambda values: 4.0,
        )


def test_cpp_request_fails_when_native_function_is_missing(monkeypatch):
    _fake_cpp(monkeypatch)

    with pytest.raises(NotImplementedError):
        _backend.select_backend("estimate_mean", backend="cpp")


def test_python_request_fails_without_python_implementation():
    with pytest.raises(
        NotImplementedError, match="No Python implementation"
    ):
        _backend.select_backend("estimate_mean", backend="python")


def test_auto_fails_clearly_when_neither_implementation_exists(monkeypatch):
    _fake_cpp(monkeypatch)

    with pytest.raises(NotImplementedError):
        _backend.select_backend("not_implemented_anywhere", backend="auto")


def test_cpp_selection_returns_the_exact_native_callable(monkeypatch):
    native = lambda values: tuple(values)
    _fake_cpp(monkeypatch, convert_values=native)

    function, selected = _backend.select_backend(
        "convert_values", backend="cpp"
    )

    assert selected == "cpp"
    assert function is native


def test_selector_does_not_modify_python_fallback(monkeypatch):
    _fake_cpp(monkeypatch, native_only=lambda: "native")
    python_function = lambda: "python"

    function, selected = _backend.select_backend(
        "native_only", backend="python", python_function=python_function
    )

    assert selected == "python"
    assert function is python_function


@pytest.mark.parametrize("backend", ["AUTO", "Python", "Cpp", ""])
def test_backend_names_are_validated_consistently(backend):
    # The selector's documented interface uses lowercase backend names.
    with pytest.raises(ValueError):
        _backend.select_backend("anything", backend=backend)
