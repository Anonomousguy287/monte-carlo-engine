from types import SimpleNamespace

import pytest

from montecarlo import _backend


def test_cpp_available_reports_current_status():
    assert isinstance(_backend.cpp_available(), bool)


def test_available_backends_always_includes_python():
    assert "python" in _backend.available_backends()


def test_selects_python_when_requested():
    def python_function(values):
        return sum(values) / len(values)

    function, selected = _backend.select_backend(
        "estimate_mean",
        backend="python",
        python_function=python_function,
    )

    assert selected == "python"
    assert function([2.0, 4.0, 6.0]) == 4.0


def test_rejects_unknown_backend():
    with pytest.raises(ValueError):
        _backend.select_backend(
            "estimate_mean",
            backend="gpu",
        )


def test_auto_uses_cpp_when_function_exists(monkeypatch):
    def cpp_function(values):
        return 123.0

    fake_cpp = SimpleNamespace(
        estimate_mean=cpp_function
    )

    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(_backend, "_cpp_core", fake_cpp)

    function, selected = _backend.select_backend(
        "estimate_mean",
        backend="auto",
        python_function=lambda values: 4.0,
    )

    assert selected == "cpp"
    assert function([1.0, 2.0]) == 123.0


def test_auto_falls_back_to_python_when_cpp_function_missing(monkeypatch):
    fake_cpp = SimpleNamespace()

    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(_backend, "_cpp_core", fake_cpp)

    def python_function(values):
        return 4.0

    function, selected = _backend.select_backend(
        "estimate_mean",
        backend="auto",
        python_function=python_function,
    )

    assert selected == "python"
    assert function([1.0, 2.0]) == 4.0


def test_cpp_request_fails_when_function_missing(monkeypatch):
    fake_cpp = SimpleNamespace()

    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(_backend, "_cpp_core", fake_cpp)

    with pytest.raises(NotImplementedError):
        _backend.select_backend(
            "estimate_mean",
            backend="cpp",
        )

def test_cpp_request_fails_when_extension_unavailable(monkeypatch):
    monkeypatch.setattr(_backend, "CPP_AVAILABLE", False)
    monkeypatch.setattr(_backend, "_cpp_core", None)

    with pytest.raises(RuntimeError, match="C\\+\\+ backend is unavailable"):
        _backend.select_backend(
            "estimate_mean",
            backend="cpp",
            python_function=lambda values: 4.0,
        )


def test_python_request_fails_without_python_implementation():
    with pytest.raises(NotImplementedError, match="No Python implementation"):
        _backend.select_backend(
            "estimate_mean",
            backend="python",
        )


def test_auto_uses_python_when_extension_unavailable(monkeypatch):
    monkeypatch.setattr(_backend, "CPP_AVAILABLE", False)
    monkeypatch.setattr(_backend, "_cpp_core", None)

    def python_function(values):
        return sum(values) / len(values)

    function, selected = _backend.select_backend(
        "estimate_mean",
        backend="auto",
        python_function=python_function,
    )

    assert selected == "python"
    assert function([2.0, 4.0, 6.0]) == 4.0