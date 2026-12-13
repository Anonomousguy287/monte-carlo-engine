"""Tests for Monte Carlo estimators."""

from statistics import NormalDist

import numpy as np
import pytest

from montecarlo.simulation.estimators import (
    Estimate,
    SequentialMean,
    _check_observations,
    _check_samples,
    _interval,
    _summarise,
    _wilson_interval,
    estimate_mean,
    estimate_probability,
    estimate_variance,
    integrate,
    integrate_box,
)


def deterministic_sampler(values):
    values = np.asarray(values)

    def sampler(n, rng):
        assert n == len(values)
        return values.copy()

    return sampler


@pytest.fixture
def uniform_sampler():
    return lambda n, rng: rng.uniform(0.0, 1.0, size=n)


@pytest.fixture
def normal_sampler():
    return lambda n, rng: rng.standard_normal(n)


# Estimate value object

def test_estimate_stores_fields():
    result = Estimate(2.0, 0.1, (1.8, 2.2), 100)
    assert result.value == 2.0
    assert result.standard_error == 0.1
    assert result.confidence_interval == (1.8, 2.2)
    assert result.samples == 100


# Shared validation and confidence intervals

@pytest.mark.parametrize("samples", [0, 1, -1, 2.5, True, np.nan])
def test_estimators_reject_invalid_sample_counts(samples, uniform_sampler):
    with pytest.raises(ValueError):
        estimate_mean(lambda x: x, uniform_sampler, samples=samples)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1, np.nan, np.inf])
def test_interval_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        _interval(1.0, 0.1, confidence)


def test_interval_matches_normal_quantile():
    value, se, confidence = 10.0, 2.0, 0.95
    z = NormalDist().inv_cdf(0.975)
    assert _interval(value, se, confidence) == pytest.approx(
        (value - z * se, value + z * se)
    )


def test_interval_is_symmetric():
    lower, upper = _interval(5.0, 0.5, 0.95)
    assert (lower + upper) / 2 == pytest.approx(5.0)


def test_interval_accepts_zero_standard_error():
    assert _interval(3.0, 0.0, 0.95) == (3.0, 3.0)


def test_interval_rejects_invalid_standard_error():
    for se in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            _interval(1.0, se, 0.95)


# Wilson interval

def test_wilson_interval_is_bounded():
    lower, upper = _wilson_interval(5, 10, 0.95)
    assert 0 <= lower <= upper <= 1


def test_wilson_interval_zero_successes():
    lower, upper = _wilson_interval(0, 100, 0.95)
    assert lower == 0.0
    assert 0.0 < upper < 1.0


def test_wilson_interval_all_successes():
    lower, upper = _wilson_interval(100, 100, 0.95)
    assert 0.0 < lower < 1.0
    assert upper == 1.0


def test_wilson_interval_zero_trials():
    assert _wilson_interval(0, 0, 0.95) == (0.0, 1.0)


@pytest.mark.parametrize(
    "successes, samples",
    [(-1, 10), (11, 10), (1, 0), (0, -1)],
)
def test_wilson_interval_rejects_invalid_counts(successes, samples):
    with pytest.raises(ValueError):
        _wilson_interval(successes, samples, 0.95)


# Observation validation

def test_check_observations_converts_integer_values_to_float():
    result = _check_observations(np.array([1, 2, 3]), 3, "test")
    assert result.dtype == float


def test_check_observations_rejects_wrong_shape():
    with pytest.raises(ValueError, match="one value per sample"):
        _check_observations(np.array([[1, 2], [3, 4]]), 2, "test")


@pytest.mark.parametrize(
    "values",
    [[1.0, np.nan], [1.0, np.inf], [1.0, -np.inf]],
)
def test_check_observations_rejects_non_finite_values(values):
    with pytest.raises(ValueError, match="non-finite"):
        _check_observations(np.array(values), 2, "test")


def test_check_observations_rejects_complex_values():
    with pytest.raises(ValueError, match="real-valued"):
        _check_observations(np.array([1 + 2j, 2 + 3j]), 2, "test")


def test_check_observations_rejects_non_numeric_values():
    with pytest.raises(ValueError, match="numeric"):
        _check_observations(np.array(["one", "two"]), 2, "test")


# Summary statistics

def test_summarise_calculates_mean_and_standard_error():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    result = _summarise(values)
    assert result.value == pytest.approx(np.mean(values))
    assert result.standard_error == pytest.approx(
        np.std(values, ddof=1) / np.sqrt(values.size)
    )
    assert result.samples == 4


def test_summarise_returns_interval_containing_mean():
    result = _summarise(np.array([1.0, 2.0, 3.0, 4.0]))
    lower, upper = result.confidence_interval
    assert lower < result.value < upper


@pytest.mark.parametrize(
    "values",
    [np.array([]), np.array([1.0]), np.array([[1.0, 2.0]])],
)
def test_summarise_rejects_invalid_size_or_dimensions(values):
    with pytest.raises(ValueError):
        _summarise(values)


@pytest.mark.parametrize(
    "values",
    [np.array([1.0, np.nan]), np.array([1.0, np.inf])],
)
def test_summarise_rejects_non_finite_values(values):
    with pytest.raises(ValueError):
        _summarise(values)


def test_summarise_rejects_complex_values():
    with pytest.raises(ValueError):
        _summarise(np.array([1 + 1j, 2 + 2j]))


def test_summarise_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        _summarise(np.array([1.0, 2.0]), confidence=1.0)


# Mean estimation

def test_estimate_mean_of_standard_normal(normal_sampler):
    result = estimate_mean(lambda x: x, normal_sampler, 100_000, seed=42)
    assert abs(result.value) < 5 * result.standard_error


def test_estimate_mean_of_squared_standard_normal(normal_sampler):
    result = estimate_mean(lambda x: x**2, normal_sampler, 100_000, seed=42)
    assert abs(result.value - 1.0) < 5 * result.standard_error


def test_estimate_mean_reproducible(uniform_sampler):
    first = estimate_mean(lambda x: x, uniform_sampler, 1000, seed=123)
    second = estimate_mean(lambda x: x, uniform_sampler, 1000, seed=123)
    assert first == second


def test_estimate_mean_rejects_wrong_function_shape():
    with pytest.raises(ValueError, match="one value per sample"):
        estimate_mean(lambda x: np.ones((len(x), 1)),
                      lambda n, rng: rng.random(n), 100)


def test_estimate_mean_rejects_nan_function_output():
    with pytest.raises(ValueError, match="non-finite"):
        estimate_mean(lambda x: np.full(x.shape, np.nan),
                      lambda n, rng: rng.random(n), 100)


def test_estimate_mean_rejects_complex_function_output():
    with pytest.raises(ValueError, match="real-valued"):
        estimate_mean(lambda x: x + 1j,
                      lambda n, rng: rng.random(n), 100)


def test_estimate_mean_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        estimate_mean(lambda x: x, lambda n, rng: rng.random(n),
                      100, confidence=1.0)


# Variance estimation

def test_estimate_variance_of_standard_normal(normal_sampler):
    result = estimate_variance(lambda x: x, normal_sampler, 200_000, seed=42)
    assert abs(result.value - 1.0) < 5 * result.standard_error


def test_estimate_variance_matches_sample_variance():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    result = estimate_variance(lambda x: x, deterministic_sampler(values), 4)
    assert result.value == pytest.approx(np.var(values, ddof=1))


def test_estimate_variance_of_constant_function(uniform_sampler):
    result = estimate_variance(
        lambda x: np.full_like(x, 5.0), uniform_sampler, 1000, seed=42
    )
    assert result.value == pytest.approx(0.0)
    assert result.standard_error == pytest.approx(0.0)
    assert result.confidence_interval == pytest.approx((0.0, 0.0))


def test_estimate_variance_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        estimate_variance(lambda x: x, lambda n, rng: rng.random(n),
                          100, confidence=0.0)


def test_estimate_variance_rejects_complex_output():
    with pytest.raises(ValueError):
        estimate_variance(lambda x: x + 1j,
                          lambda n, rng: rng.random(n), 100)


# Probability estimation

def test_probability_standard_normal_tail(normal_sampler):
    result = estimate_probability(
        lambda x: x > 1.96, normal_sampler, 300_000, seed=7
    )
    assert abs(result.value - 0.025) < 5 * result.standard_error


def test_probability_always_true(uniform_sampler):
    result = estimate_probability(lambda x: x >= 0, uniform_sampler, 1000, seed=42)
    assert result.value == 1.0
    assert result.standard_error == 0.0
    assert result.confidence_interval[1] == 1.0


def test_probability_always_false(uniform_sampler):
    result = estimate_probability(lambda x: x > 2, uniform_sampler, 1000, seed=42)
    assert result.value == 0.0
    assert result.standard_error == 0.0
    assert result.confidence_interval[0] == 0.0


def test_probability_accepts_boolean_output():
    result = estimate_probability(
        lambda x: x > 0.5,
        lambda n, rng: np.full(n, 0.75),
        100,
    )
    assert result.value == 1.0


def test_probability_accepts_zero_one_output():
    result = estimate_probability(
        lambda x: np.ones(len(x)),
        lambda n, rng: rng.random(n),
        100,
    )
    assert result.value == 1.0


@pytest.mark.parametrize(
    "event_values",
    [
        np.array([0, 1, 2, 0]),
        np.array([0.0, 0.5, 1.0, 0.0]),
        np.array(["yes", "no", "yes", "no"]),
    ],
)
def test_probability_rejects_invalid_event_values(event_values):
    with pytest.raises(ValueError, match="boolean or 0/1"):
        estimate_probability(
            lambda x: event_values, lambda n, rng: rng.random(n), 4
        )


def test_probability_rejects_wrong_event_shape():
    with pytest.raises(ValueError, match="one value per sample"):
        estimate_probability(
            lambda x: np.ones((len(x), 1)),
            lambda n, rng: rng.random(n),
            10,
        )


def test_probability_rejects_complex_event_values():
    with pytest.raises(ValueError):
        estimate_probability(
            lambda x: np.ones(len(x), dtype=complex),
            lambda n, rng: rng.random(n),
            10,
        )


# One-dimensional integration

def test_integrate_x_squared():
    result = integrate(lambda x: x**2, 0.0, 1.0, 200_000, seed=7)
    assert abs(result.value - 1.0 / 3.0) < 5 * result.standard_error


def test_integrate_constant_function():
    result = integrate(lambda x: np.ones_like(x), 2.0, 5.0, 1000, seed=42)
    assert result.value == pytest.approx(3.0)
    assert result.standard_error == pytest.approx(0.0)


def test_integrate_linear_function():
    result = integrate(lambda x: x, 0.0, 2.0, 200_000, seed=42)
    assert abs(result.value - 2.0) < 5 * result.standard_error


@pytest.mark.parametrize(
    "lower, upper",
    [(1.0, 1.0), (2.0, 1.0), (np.nan, 1.0),
     (0.0, np.inf), (-np.inf, 1.0)],
)
def test_integrate_rejects_invalid_bounds(lower, upper):
    with pytest.raises(ValueError):
        integrate(lambda x: x, lower, upper, samples=100)


def test_integrate_rejects_complex_bounds():
    with pytest.raises(ValueError):
        integrate(lambda x: x, 0 + 1j, 1, samples=100)


# Multidimensional integration

def test_integrate_box_constant_function():
    result = integrate_box(
        lambda x: np.ones(x.shape[0]),
        [0.0, 0.0], [2.0, 3.0], 1000, seed=42,
    )
    assert result.value == pytest.approx(6.0)
    assert result.standard_error == pytest.approx(0.0)


def test_integrate_box_linear_function():
    result = integrate_box(
        lambda x: x[:, 0] + x[:, 1],
        [0.0, 0.0], [1.0, 1.0], 200_000, seed=42,
    )
    assert abs(result.value - 1.0) < 5 * result.standard_error


def test_integrate_box_three_dimensions():
    result = integrate_box(
        lambda x: np.ones(x.shape[0]),
        [0.0, 0.0, 0.0], [1.0, 2.0, 3.0], 1000, seed=42,
    )
    assert result.value == pytest.approx(6.0)


def test_integrate_box_accepts_numpy_bounds():
    result = integrate_box(
        lambda x: np.ones(x.shape[0]),
        np.array([0.0, 0.0]), np.array([2.0, 2.0]),
        1000, seed=42,
    )
    assert result.value == pytest.approx(4.0)


def test_integrate_box_rejects_empty_bounds():
    with pytest.raises(ValueError, match="cannot be empty"):
        integrate_box(lambda x: x, [], [], samples=100)


def test_integrate_box_rejects_different_shapes():
    with pytest.raises(ValueError, match="same shape"):
        integrate_box(lambda x: x, [0.0, 0.0], [1.0], samples=100)


def test_integrate_box_rejects_non_1d_bounds():
    with pytest.raises(ValueError, match="one-dimensional"):
        integrate_box(lambda x: x, [[0.0, 0.0]], [[1.0, 1.0]], samples=100)


@pytest.mark.parametrize(
    "lower, upper",
    [
        ([0.0], [np.inf]),
        ([np.nan], [1.0]),
        ([2.0], [1.0]),
        ([0.0, 0.0], [1.0, -1.0]),
    ],
)
def test_integrate_box_rejects_invalid_bounds(lower, upper):
    with pytest.raises(ValueError):
        integrate_box(lambda x: x[:, 0], lower, upper, samples=100)


def test_integrate_box_rejects_complex_bounds():
    with pytest.raises(ValueError):
        integrate_box(lambda x: x[:, 0], [0 + 1j], [1 + 0j], samples=100)


def test_integrate_box_rejects_volume_overflow():
    with pytest.raises(ValueError, match="Volume is too large"):
        integrate_box(
            lambda x: np.ones(x.shape[0]),
            [-1e200, -1e200], [1e200, 1e200],
            samples=10,
        )


# SequentialMean / Welford accumulator

def test_sequential_mean_initial_state():
    estimator = SequentialMean()
    assert estimator.n == 0
    assert estimator.mean == 0.0
    assert estimator.M2 == 0.0


def test_sequential_mean_single_batch():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    estimator = SequentialMean()
    estimator.update(values)
    assert estimator.n == 4
    assert estimator.mean == pytest.approx(np.mean(values))
    assert estimator.variance == pytest.approx(np.var(values, ddof=1))


def test_sequential_mean_multiple_batches():
    estimator = SequentialMean()
    estimator.update([1.0, 2.0])
    estimator.update([3.0, 4.0])
    assert estimator.n == 4
    assert estimator.mean == pytest.approx(2.5)
    assert estimator.variance == pytest.approx(5.0 / 3.0)


def test_sequential_mean_matches_numpy_for_scalar_updates():
    values = np.array([2.0, 5.0, 3.0, 8.0, 1.0, 4.0])
    estimator = SequentialMean()
    for value in values:
        estimator.update(value)
    assert estimator.mean == pytest.approx(np.mean(values))
    assert estimator.variance == pytest.approx(np.var(values, ddof=1))


def test_sequential_mean_matches_numpy_for_unequal_batches():
    values = np.arange(1.0, 101.0)
    estimator = SequentialMean()
    estimator.update(values[:20])
    estimator.update(values[20:65])
    estimator.update(values[65:])
    assert estimator.mean == pytest.approx(np.mean(values))
    assert estimator.variance == pytest.approx(np.var(values, ddof=1))


def test_sequential_mean_standard_error():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    estimator = SequentialMean()
    estimator.update(values)
    expected = np.sqrt(np.var(values, ddof=1) / values.size)
    assert estimator.standard_error == pytest.approx(expected)


def test_sequential_mean_result():
    estimator = SequentialMean()
    estimator.update([1.0, 2.0, 3.0, 4.0])
    result = estimator.result()
    assert isinstance(result, Estimate)
    assert result.value == pytest.approx(2.5)
    assert result.samples == 4
    assert result.standard_error > 0
    lower, upper = result.confidence_interval
    assert lower < result.value < upper


def test_sequential_mean_constant_values():
    estimator = SequentialMean()
    estimator.update([5.0, 5.0, 5.0])
    assert estimator.mean == pytest.approx(5.0)
    assert estimator.variance == pytest.approx(0.0)
    assert estimator.standard_error == pytest.approx(0.0)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1, np.nan])
def test_sequential_mean_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        SequentialMean(confidence=confidence)


def test_sequential_mean_rejects_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        SequentialMean().update(np.array([]))


def test_sequential_mean_rejects_multidimensional_batch():
    with pytest.raises(ValueError, match="one-dimensional"):
        SequentialMean().update(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_sequential_mean_rejects_non_numeric_values():
    with pytest.raises(ValueError, match="numeric"):
        SequentialMean().update(np.array(["a", "b"]))


@pytest.mark.parametrize(
    "values",
    [np.array([1.0, np.nan]), np.array([1.0, np.inf]),
     np.array([1.0, -np.inf])],
)
def test_sequential_mean_rejects_non_finite_values(values):
    with pytest.raises(ValueError, match="finite"):
        SequentialMean().update(values)


def test_sequential_mean_rejects_complex_values():
    with pytest.raises(ValueError, match="real-valued"):
        SequentialMean().update(np.array([1 + 2j, 2 + 3j]))


def test_sequential_mean_variance_requires_two_samples():
    estimator = SequentialMean()
    estimator.update(1.0)
    with pytest.raises(ValueError):
        _ = estimator.variance


def test_sequential_mean_standard_error_requires_two_samples():
    estimator = SequentialMean()
    estimator.update(1.0)
    with pytest.raises(ValueError):
        _ = estimator.standard_error


def test_sequential_mean_result_requires_two_samples():
    with pytest.raises(ValueError):
        SequentialMean().result()


def test_sequential_mean_handles_large_values():
    values = np.array([1e10, 1e10 + 1, 1e10 + 2, 1e10 + 3])
    estimator = SequentialMean()
    estimator.update(values)
    assert estimator.mean == pytest.approx(np.mean(values))
    assert estimator.variance == pytest.approx(np.var(values, ddof=1))


def test_sequential_mean_custom_confidence_is_used():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    narrow = SequentialMean(confidence=0.80)
    wide = SequentialMean(confidence=0.99)
    narrow.update(values)
    wide.update(values)
    nlo, nhi = narrow.result().confidence_interval
    wlo, whi = wide.result().confidence_interval
    assert wlo < nlo
    assert whi > nhi
