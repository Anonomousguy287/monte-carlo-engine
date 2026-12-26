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


def test_dispatch_python_backend_does_not_call_cpp(monkeypatch):
    _fake_cpp(monkeypatch, example=lambda: "cpp")

    result = _backend.dispatch(
        "example",
        backend="python",
        python_call=lambda: "python",
        cpp_call=lambda: "cpp",
    )

    assert result == "python"


def test_dispatch_auto_uses_cpp_when_available(monkeypatch):
    _fake_cpp(monkeypatch, example=lambda: "native result")

    result = _backend.dispatch(
        "example",
        backend="auto",
        python_call=lambda: "python result",
        cpp_call=lambda: _backend.cpp_function("example")(),
    )

    assert result == "native result"


def test_dispatch_auto_falls_back_when_cpp_call_missing(monkeypatch):
    _fake_cpp(monkeypatch, example=lambda: "native result")

    result = _backend.dispatch(
        "example",
        backend="auto",
        python_call=lambda: "python result",
    )

    assert result == "python result"


def test_dispatch_cpp_requires_cpp_call(monkeypatch):
    _fake_cpp(monkeypatch, example=lambda: "native result")

    with pytest.raises(NotImplementedError):
        _backend.dispatch(
            "example",
            backend="cpp",
            python_call=lambda: "python result",
        )


def test_dispatch_cpp_uses_native_implementation(monkeypatch):
    _fake_cpp(monkeypatch, example=lambda value: value * 2)

    result = _backend.dispatch(
        "example",
        backend="cpp",
        python_call=lambda: 0,
        cpp_call=lambda: _backend.cpp_function("example")(5),
    )

    assert result == 10

@pytest.mark.parametrize("function_name", ["", None, 123])
def test_cpp_function_rejects_invalid_function_names(function_name):
    with pytest.raises(ValueError, match="function_name"):
        _backend.cpp_function(function_name)


@pytest.mark.parametrize("function_name", ["", None, 123])
def test_select_backend_rejects_invalid_function_names(function_name):
    with pytest.raises(ValueError, match="function_name"):
        _backend.select_backend(function_name)


@pytest.mark.parametrize("function_name", ["", None, 123])
def test_dispatch_rejects_invalid_function_names(function_name):
    with pytest.raises(ValueError, match="function_name"):
        _backend.dispatch(
            function_name,
            python_call=lambda: "python",
        )

def test_dispatch_does_not_fallback_after_cpp_runtime_error(monkeypatch):
    _fake_cpp(monkeypatch, example=lambda: "native")

    def failing_cpp_call():
        raise RuntimeError("native execution failed")

    python_called = False

    def python_call():
        nonlocal python_called
        python_called = True
        return "python"

    with pytest.raises(RuntimeError, match="native execution failed"):
        _backend.dispatch(
            "example",
            backend="auto",
            python_call=python_call,
            cpp_call=failing_cpp_call,
        )

    assert python_called is False