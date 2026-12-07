import numpy as np
import pytest

from montecarlo.simulation.variance_reduction import (
    _summarise,
    estimate_antithetic_uniform,
    estimate_control_variates,
    estimate_importance_sampling,
)


def test_summarise_returns_mean_standard_error_and_interval():
    result = _summarise(np.array([1.0, 2.0, 3.0, 4.0]), 0.95)

    assert result.value == pytest.approx(2.5)
    assert result.standard_error == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2)
    assert result.confidence_interval[0] < result.value < result.confidence_interval[1]
    assert result.samples == 4


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1, float("nan")])
def test_summarise_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        _summarise(np.array([1.0, 2.0]), confidence)


@pytest.mark.parametrize(
    "values",
    [np.array([1.0]), np.array([1.0, np.nan]), np.array([1.0, np.inf])],
)
def test_summarise_rejects_too_few_or_non_finite_values(values):
    with pytest.raises(ValueError):
        _summarise(values, 0.95)


def test_antithetic_uniform_identity_transform_gives_correct_mean():
    result = estimate_antithetic_uniform(
        function=lambda x: x,
        transform=lambda u: u,
        samples=1000,
        seed=123,
    )

    assert result.value == pytest.approx(0.5)
    assert result.samples == 500  # Pair averages are the observations.


def test_antithetic_uniform_is_reproducible():
    kwargs = dict(
        function=lambda x: x**2,
        transform=lambda u: u,
        samples=100,
        seed=42,
    )
    first = estimate_antithetic_uniform(**kwargs)
    second = estimate_antithetic_uniform(**kwargs)

    assert first.value == second.value
    assert first.standard_error == second.standard_error


@pytest.mark.parametrize("samples", [1, 3, 10.5, True])
def test_antithetic_rejects_invalid_sample_count(samples):
    with pytest.raises(ValueError):
        estimate_antithetic_uniform(lambda x: x, lambda u: u, samples)


def test_antithetic_rejects_wrong_transform_shape():
    with pytest.raises(ValueError, match="transform"):
        estimate_antithetic_uniform(
            lambda x: x, lambda u: np.array(1.0), samples=10
        )


def test_antithetic_rejects_non_finite_function_output():
    with pytest.raises(ValueError, match="function"):
        estimate_antithetic_uniform(
            lambda x: np.full(x.shape, np.nan),
            lambda u: u,
            samples=10,
        )


def _uniform_sampler(n, rng):
    return rng.random(n)


def test_control_variates_with_known_linear_control_mean():
    # Since function(x) = 3*x and E[x] = 0.5, the adjusted estimate
    # should be exactly 1.5 (up to floating-point precision).
    result = estimate_control_variates(
        function=lambda x: 3.0 * x,
        control=lambda x: x,
        control_mean=0.5,
        sampler=_uniform_sampler,
        samples=500,
    )