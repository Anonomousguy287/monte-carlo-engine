"""Integration tests for Python API -> backend -> pybind11 dispatch.

Most tests use a fake native module so they run on machines without the
compiled extension. The final smoke test exercises the real extension when
it is importable.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from montecarlo import _backend


def _install_fake_cpp(monkeypatch, **functions):
    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(_backend, "_cpp_core", SimpleNamespace(**functions))


def test_running_mean_dispatches_to_native_adapter(monkeypatch):
    from montecarlo.simulation import convergence

    calls = []
    fake = SimpleNamespace(
        running_mean_history=lambda values: calls.append(values) or [2.0, 3.0]
    )
    _install_fake_cpp(monkeypatch, **vars(fake))

    result = convergence.running_mean(np.array([2.0, 4.0]))

    np.testing.assert_array_equal(result, [2.0, 3.0])
    assert len(calls) == 1


def test_sampling_python_backend_preserves_numpy_rng_sequence():
    from montecarlo.simulation.sampling import normal, uniform, exponential

    expected_rng = np.random.default_rng(123)
    actual_rng = np.random.default_rng(123)
    expected = expected_rng.uniform(-2.0, 3.0, size=5)
    actual = uniform(-2.0, 3.0, size=5, rng=actual_rng, backend="python")
    np.testing.assert_array_equal(actual, expected)

    expected_rng = np.random.default_rng(123)
    actual_rng = np.random.default_rng(123)
    expected = -0.7 * np.log1p(-expected_rng.random(5))
    actual = exponential(0.7, size=5, rng=actual_rng, backend="python")
    np.testing.assert_array_equal(actual, expected)

    expected_rng = np.random.default_rng(123)
    actual_rng = np.random.default_rng(123)
    u1 = np.maximum(expected_rng.random(3), np.finfo(float).tiny)
    u2 = expected_rng.random(3)
    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * np.pi * u2
    expected_values = np.empty(6)
    expected_values[0::2] = radius * np.cos(angle)
    expected_values[1::2] = radius * np.sin(angle)
    actual = normal(5, rng=actual_rng, backend="python")
    np.testing.assert_array_equal(actual, expected_values[:5])


def test_estimate_mean_dispatches_native_statistics(monkeypatch):
    from montecarlo.simulation.estimators import estimate_mean

    calls = []
    fake = SimpleNamespace(
        estimate_mean=lambda values: calls.append("mean") or float(np.mean(values)),
        estimate_standard_error=lambda values: (
            calls.append("se")
            or float(np.std(values, ddof=1) / np.sqrt(len(values)))
        ),
    )
    _install_fake_cpp(monkeypatch, **vars(fake))

    # The user-supplied function and sampler are Python callbacks. The wrapper
    # evaluates them in Python, then sends the resulting numeric data to C++.
    result = estimate_mean(
        lambda x: x,
        lambda n, rng: np.arange(n, dtype=float),
        4,
        seed=1,
    )

    assert result.value == pytest.approx(1.5)
    assert calls == ["mean", "se"]


def test_explicit_cpp_requires_compatible_sampling_adapter(monkeypatch):
    from montecarlo.simulation import sampling

    _install_fake_cpp(monkeypatch)

    with pytest.raises(NotImplementedError, match="no compatible adapter"):
        sampling.uniform(size=4, backend="cpp")


def test_normal_uses_native_seed_adapter_in_auto_mode(monkeypatch):
    from montecarlo.simulation.sampling import normal

    captured = {}

    def native(count, mean, standard_deviation, seed):
        captured.update(
            count=count,
            mean=mean,
            standard_deviation=standard_deviation,
            seed=seed,
        )
        return [0.25] * count

    _install_fake_cpp(monkeypatch, normal_samples=native)

    result = normal((2, 2), rng=np.random.default_rng(7))

    assert result.shape == (2, 2)
    assert np.all(result == 0.25)
    assert captured["count"] == 4
    assert captured["mean"] == 0.0
    assert captured["standard_deviation"] == 1.0
    assert isinstance(captured["seed"], int)


def test_running_variance_small_input_falls_back_in_auto(monkeypatch):
    from montecarlo.simulation.convergence import running_variance

    _install_fake_cpp(
        monkeypatch,
        running_variance_history=lambda values: (
            (_ for _ in ()).throw(AssertionError("C++ must not be called"))
        ),
    )

    np.testing.assert_array_equal(
        running_variance(np.array([3.0])), [0.0]
    )
    with pytest.raises(NotImplementedError):
        running_variance(np.array([3.0]), backend="cpp")


def test_error_vs_sample_size_adapts_native_points(monkeypatch):
    from montecarlo.simulation.convergence import error_vs_sample_size

    def native(sizes, errors):
        return [
            SimpleNamespace(sample_size=int(n), error=float(e))
            for n, e in zip(sizes, errors)
        ]

    _install_fake_cpp(monkeypatch, error_vs_sample_size=native)

    sizes, errors = error_vs_sample_size(
        np.array([1.0, 2.0, 3.0, 4.0]),
        2.5,
        sample_sizes=np.array([2, 4]),
    )

    np.testing.assert_array_equal(sizes, [2, 4])
    np.testing.assert_allclose(errors, [1.0, 0.0])


def test_brownian_motion_uses_native_options_adapter(monkeypatch):
    from montecarlo.simulation.random_walks import brownian_motion

    captured = {}

    class Options:
        initial_value = 0.0
        duration = 0.0
        volatility = 0.0

    def native(steps, seed, options):
        captured.update(
            steps=steps,
            seed=seed,
            initial=options.initial_value,
            duration=options.duration,
            volatility=options.volatility,
        )
        return SimpleNamespace(values=[2.0, 2.5, 3.0])

    _install_fake_cpp(
        monkeypatch,
        BrownianOptions=Options,
        simulate_brownian_motion=native,
    )

    result = brownian_motion(
        2, dt=0.25, initial_position=2.0, rng=np.random.default_rng(9)
    )

    np.testing.assert_array_equal(result, [2.0, 2.5, 3.0])
    assert captured["duration"] == 0.5
    assert captured["volatility"] == 1.0


def test_asymmetric_random_walk_falls_back_in_auto(monkeypatch):
    from montecarlo.simulation.random_walks import discrete_random_walk

    def should_not_run(*args, **kwargs):
        raise AssertionError("incompatible native adapter must not be called")

    _install_fake_cpp(
        monkeypatch,
        RandomWalkOptions=object,
        simulate_random_walk_1d=should_not_run,
    )

    result = discrete_random_walk(
        4,
        up_step=2.0,
        down_step=-1.0,
        rng=np.random.default_rng(2),
    )

    assert result.shape == (5,)
    with pytest.raises(NotImplementedError):
        discrete_random_walk(
            4,
            up_step=2.0,
            down_step=-1.0,
            backend="cpp",
        )


def test_python_callbacks_are_evaluated_safely_before_native_statistics(monkeypatch):
    """Regression test for callback-based estimators.

    This verifies the Python callback path remains functional when native
    statistics are selected. It is not, by itself, proof that a C++ binding
    releases the GIL; see the GIL note in the accompanying instructions.
    """
    from montecarlo.simulation.estimators import estimate_mean

    callback_calls = []

    def payoff(x):
        callback_calls.append(x)
        return x * x

    def sampler(n, rng):
        return np.arange(1, n + 1, dtype=float)

    _install_fake_cpp(
        monkeypatch,
        estimate_mean=lambda values: float(np.mean(values)),
        estimate_standard_error=lambda values: float(
            np.std(values, ddof=1) / np.sqrt(len(values))
        ),
    )

    result = estimate_mean(payoff, sampler, 4, seed=3)

    assert result.value == pytest.approx(7.5)
    assert len(callback_calls) == 1
    np.testing.assert_array_equal(
        callback_calls[0],
        np.array([1.0, 2.0, 3.0, 4.0])
    )


@pytest.mark.skipif(
    not _backend.cpp_available(),
    reason="compiled C++ extension is not loadable",
)
def test_real_cpp_backend_smoke_integration():
    from montecarlo.simulation.convergence import (
        running_mean,
        running_variance,
        convergence_rate,
    )
    from montecarlo.simulation.sampling import normal, uniform, exponential
    from montecarlo.simulation.estimators import estimate_mean
    from montecarlo.simulation.random_walks import (
        discrete_random_walk,
        brownian_motion,
        geometric_brownian_motion,
    )

    from montecarlo.simulation.parallel import (
        parallel_uniform_samples,
        parallel_normal_samples,
        parallel_mean,
        parallel_pi,
    )

    values = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        running_mean(values, backend="cpp"), [1.0, 1.5, 2.0, 2.5]
    )
    np.testing.assert_allclose(
        running_variance(values, backend="cpp"),
        [0.0, 0.5, 1.0, 5.0 / 3.0],
    )
    assert convergence_rate(
        np.array([10.0, 100.0]),
        np.array([0.1, 0.01]),
        backend="cpp",
    ) == pytest.approx(1.0)

    assert normal(
        (3, 4), rng=np.random.default_rng(4), backend="cpp"
    ).shape == (3, 4)
    assert uniform(
        -1.0, 2.0, size=20, rng=np.random.default_rng(4), backend="cpp"
    ).shape == (20,)
    assert exponential(
        2.0, size=20, rng=np.random.default_rng(4), backend="cpp"
    ).shape == (20,)

    assert discrete_random_walk(
        8, rng=np.random.default_rng(4), backend="cpp"
    ).shape == (9,)
    assert brownian_motion(
        8, rng=np.random.default_rng(4), backend="cpp"
    ).shape == (9,)
    assert geometric_brownian_motion(
        100.0, 0.05, 0.2, 8,
        rng=np.random.default_rng(4), backend="cpp",
    ).shape == (9,)

    estimate = estimate_mean(
        lambda x: x,
        lambda n, rng: np.arange(n, dtype=float),
        4,
        seed=1,
        backend="cpp",
    )
    assert estimate.value == pytest.approx(1.5)
    assert estimate.samples == 4

        # Parallel native backend
    parallel_uniform = parallel_uniform_samples(
        100, seed=42, backend="cpp"
    )
    assert parallel_uniform.shape == (100,)
    assert np.all(np.isfinite(parallel_uniform))

    parallel_normal = parallel_normal_samples(
        100, seed=42, backend="cpp"
    )
    assert parallel_normal.shape == (100,)
    assert np.all(np.isfinite(parallel_normal))

    mean = parallel_mean(
        [1.0, 2.0, 3.0, 4.0],
        backend="cpp",
    )
    assert mean == pytest.approx(2.5)

    pi_estimate = parallel_pi(
        10_000, seed=42, backend="cpp"
    )
    assert 0.0 <= pi_estimate <= 4.0


def test_parallel_uniform_samples_dispatches_to_cpp(monkeypatch):
    from montecarlo.simulation.parallel import parallel_uniform_samples

    captured = {}

    def native(count, seed, options=None):
        captured["count"] = count
        captured["seed"] = seed
        return [0.25] * count

    _install_fake_cpp(monkeypatch, parallel_uniform_samples=native)

    result = parallel_uniform_samples(8, seed=42)

    np.testing.assert_array_equal(result, np.full(8, 0.25))
    assert captured["count"] == 8
    assert captured["seed"] == 42


def test_parallel_normal_samples_dispatches_to_cpp(monkeypatch):
    from montecarlo.simulation.parallel import parallel_normal_samples

    captured = {}

    def native(count, mean, standard_deviation, seed, options=None):
        captured.update(
            count=count,
            mean=mean,
            standard_deviation=standard_deviation,
            seed=seed,
        )
        return [2.0] * count

    _install_fake_cpp(monkeypatch, parallel_normal_samples=native)

    result = parallel_normal_samples(
        5, mean=2.0, standard_deviation=0.5, seed=17
    )

    np.testing.assert_array_equal(result, np.full(5, 2.0))
    assert captured == {
        "count": 5,
        "mean": 2.0,
        "standard_deviation": 0.5,
        "seed": 17,
    }


def test_parallel_mean_dispatches_to_cpp(monkeypatch):
    from montecarlo.simulation.parallel import parallel_mean

    captured = {}

    def native(values, options=None):
        captured["values"] = values
        return float(np.mean(values))

    _install_fake_cpp(monkeypatch, parallel_estimate_mean=native)

    result = parallel_mean([1.0, 2.0, 3.0, 4.0])

    assert result == pytest.approx(2.5)
    np.testing.assert_array_equal(captured["values"], [1.0, 2.0, 3.0, 4.0])


def test_parallel_pi_dispatches_to_cpp(monkeypatch):
    from montecarlo.simulation.parallel import parallel_pi

    captured = {}

    def native(sample_count, seed, options=None):
        captured.update(sample_count=sample_count, seed=seed)
        return 3.14

    _install_fake_cpp(monkeypatch, parallel_estimate_pi=native)

    result = parallel_pi(10_000, seed=123)

    assert result == pytest.approx(3.14)
    assert captured == {"sample_count": 10_000, "seed": 123}


def test_parallel_auto_falls_back_to_python_when_native_missing(monkeypatch):
    from montecarlo.simulation.parallel import parallel_mean

    _install_fake_cpp(monkeypatch)

    result = parallel_mean([2.0, 4.0, 6.0])

    assert result == pytest.approx(4.0)


def test_parallel_cpp_requires_native_implementation(monkeypatch):
    from montecarlo.simulation.parallel import parallel_mean

    _install_fake_cpp(monkeypatch)

    with pytest.raises(NotImplementedError):
        parallel_mean([2.0, 4.0, 6.0], backend="cpp")


def test_parallel_python_backend_does_not_call_cpp(monkeypatch):
    from montecarlo.simulation.parallel import parallel_mean

    def should_not_run(*args, **kwargs):
        raise AssertionError("C++ must not be called")

    _install_fake_cpp(
        monkeypatch,
        parallel_estimate_mean=should_not_run,
    )

    assert parallel_mean(
        [2.0, 4.0, 6.0], backend="python"
    ) == pytest.approx(4.0)


@pytest.mark.parametrize("backend", ["auto", "cpp"])
def test_native_runtime_error_is_not_silently_hidden(monkeypatch, backend):
    from montecarlo.simulation.parallel import parallel_mean

    def failing_native(values, options=None):
        raise RuntimeError("native calculation failed")

    _install_fake_cpp(
        monkeypatch,
        parallel_estimate_mean=failing_native,
    )

    with pytest.raises(RuntimeError, match="native calculation failed"):
        parallel_mean(
            [1.0, 2.0, 3.0],
            backend=backend,
        )


import numpy as np
import pytest

@pytest.mark.parametrize(
    "function_name, call",
    [
        (
            "normal_samples",
            lambda: __import__(
                "montecarlo.simulation.sampling",
                fromlist=["normal"]
            ).normal(3, backend="cpp")
        ),
        (
            "uniform_samples",
            lambda: __import__(
                "montecarlo.simulation.sampling",
                fromlist=["uniform"]
            ).uniform(0, 1, 3, backend="cpp")
        ),
        (
            "exponential_samples",
            lambda: __import__(
                "montecarlo.simulation.sampling",
                fromlist=["exponential"]
            ).exponential(1, 3, backend="cpp")
        ),
    ],
)
def test_native_sampling_rejects_non_finite_results(
    monkeypatch, function_name, call
):
    from types import SimpleNamespace
    import montecarlo._backend as _backend

    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(
        _backend,
        "_cpp_core",
        SimpleNamespace(
            **{
                function_name: lambda *args: [0.1, float("nan"), 0.3]
            }
        ),
    )

    with pytest.raises(ValueError, match="non-finite"):
        call()


@pytest.mark.parametrize(
    "function_name, call",
    [
        (
            "parallel_uniform_samples",
            lambda: __import__(
                "montecarlo.simulation.parallel",
                fromlist=["parallel_uniform_samples"]
            ).parallel_uniform_samples(3, backend="cpp"),
        ),
        (
            "parallel_normal_samples",
            lambda: __import__(
                "montecarlo.simulation.parallel",
                fromlist=["parallel_normal_samples"]
            ).parallel_normal_samples(3, backend="cpp"),
        ),
    ],
)
def test_parallel_native_samples_reject_non_finite_results(
    monkeypatch, function_name, call
):
    from types import SimpleNamespace
    import montecarlo._backend as _backend

    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(
        _backend,
        "_cpp_core",
        SimpleNamespace(
            **{
                function_name: lambda *args: [0.1, float("nan"), 0.3]
            }
        ),
    )

    with pytest.raises(ValueError, match="non-finite"):
        call()


def test_parallel_mean_rejects_non_finite_native_result(monkeypatch):
    from types import SimpleNamespace
    import montecarlo._backend as _backend
    from montecarlo.simulation.parallel import parallel_mean

    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(
        _backend,
        "_cpp_core",
        SimpleNamespace(
            parallel_estimate_mean=lambda *args: float("nan")
        ),
    )

    with pytest.raises(ValueError, match="non-finite"):
        parallel_mean([1.0, 2.0, 3.0], backend="cpp")


@pytest.mark.parametrize("invalid_result", [float("nan"), 4.5, -0.1])
def test_parallel_pi_rejects_invalid_native_result(
    monkeypatch, invalid_result
):
    from types import SimpleNamespace
    import montecarlo._backend as _backend
    from montecarlo.simulation.parallel import parallel_pi

    monkeypatch.setattr(_backend, "CPP_AVAILABLE", True)
    monkeypatch.setattr(
        _backend,
        "_cpp_core",
        SimpleNamespace(
            parallel_estimate_pi=lambda *args: invalid_result
        ),
    )

    with pytest.raises(ValueError, match="invalid estimate"):
        parallel_pi(100, backend="cpp")
