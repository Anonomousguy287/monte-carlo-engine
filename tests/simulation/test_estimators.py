"""Tests for Monte Carlo estimators."""

from statistics import NormalDist

import numpy as np
import pytest

from montecarlo.simulation.estimators import (
    Estimate,
    SequentialMean,
    _check_observations,
    _interval,
    _summarise,
    _wilson_interval,
    estimate_mean,
    estimate_probability,
    estimate_variance,
    integrate,
    integrate_box,
)


# Fixtures and helpers

@pytest.fixture
def standard_normal_sampler():
    return lambda n, rng: rng.standard_normal(n)


@pytest.fixture
def uniform_sampler():
    return lambda n, rng: rng.uniform(0, 1, size=n)


def deterministic_sampler(values):
    """Return a sampler that always produces the supplied observations."""
    values = np.asarray(values)

    def sampler(n, rng):
        assert n == len(values)
        return values.copy()

    return sampler


# Estimate dataclass

def test_estimate_stores_values():
    result = Estimate(
        value=2.0,
        standard_error=0.1,
        confidence_interval=(1.8, 2.2),
        samples=100,
    )

    assert result.value == 2.0
    assert result.standard_error == 0.1
    assert result.confidence_interval == (1.8, 2.2)
    assert result.samples == 100


# Normal confidence interval

def test_interval_95_percent():
    value = 10.0
    se = 2.0

    lower, upper = _interval(value, se, 0.95)

    z = NormalDist().inv_cdf(0.975)

    assert lower == pytest.approx(value - z * se)
    assert upper == pytest.approx(value + z * se)


def test_interval_is_symmetric():
    lower, upper = _interval(5.0, 0.5, 0.95)

    assert (lower + upper) / 2 == pytest.approx(5.0)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1])
def test_interval_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        _interval(1.0, 0.1, confidence)


# Wilson confidence interval

def test_wilson_interval_is_inside_probability_bounds():
    lower, upper = _wilson_interval(5, 10, 0.95)

    assert 0 <= lower <= upper <= 1


def test_wilson_interval_with_zero_successes():
    lower, upper = _wilson_interval(0, 100, 0.95)

    assert lower == 0.0
    assert upper > 0.0


def test_wilson_interval_with_all_successes():
    lower, upper = _wilson_interval(100, 100, 0.95)

    assert lower < 1.0
    assert upper == 1.0


def test_wilson_interval_with_zero_samples():
    assert _wilson_interval(0, 0, 0.95) == (0.0, 1.0)


@pytest.mark.parametrize("confidence", [0, 1, -0.5, 1.5])
def test_wilson_interval_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        _wilson_interval(5, 10, confidence)


# Observation validation

def test_check_observations_accepts_valid_values():
    values = np.array([1.0, 2.0, 3.0])

    result = _check_observations(values, 3, "test")

    np.testing.assert_array_equal(result, values)


def test_check_observations_converts_to_float():
    values = np.array([1, 2, 3])

    result = _check_observations(values, 3, "test")

    assert result.dtype == float


def test_check_observations_rejects_wrong_shape():
    with pytest.raises(ValueError, match="one value per sample"):
        _check_observations(np.array([[1, 2], [3, 4]]), 2, "test")


@pytest.mark.parametrize(
    "values",
    [
        [1.0, np.nan],
        [1.0, np.inf],
        [1.0, -np.inf],
    ],
)
def test_check_observations_rejects_non_finite_values(values):
    with pytest.raises(ValueError, match="non-finite"):
        _check_observations(np.array(values), 2, "test")


# Summary statistics

def test_summarise_calculates_mean_and_standard_error():
    values = np.array([1.0, 2.0, 3.0, 4.0])

    result = _summarise(values)

    expected_mean = np.mean(values)
    expected_se = np.std(values, ddof=1) / np.sqrt(len(values))

    assert result.value == pytest.approx(expected_mean)
    assert result.standard_error == pytest.approx(expected_se)
    assert result.samples == 4


def test_summarise_returns_confidence_interval():
    result = _summarise(np.array([1.0, 2.0, 3.0, 4.0]))

    lower, upper = result.confidence_interval

    assert lower < result.value < upper


@pytest.mark.parametrize(
    "values",
    [
        np.array([]),
        np.array([1.0]),
        np.array([[1.0, 2.0]]),
    ],
)
def test_summarise_rejects_invalid_dimensions_or_size(values):
    with pytest.raises(ValueError):
        _summarise(values)


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
    ],
)
def test_summarise_rejects_non_finite_values(values):
    with pytest.raises(ValueError):
        _summarise(values)


def test_summarise_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        _summarise(np.array([1.0, 2.0]), confidence=1.0)


# Mean estimation

def test_estimate_mean_of_standard_normal(
    standard_normal_sampler,
):
    result = estimate_mean(
        function=lambda x: x,
        sampler=standard_normal_sampler,
        samples=100_000,
        seed=42,
    )

    assert abs(result.value) < 5 * result.standard_error


def test_estimate_mean_of_squared_standard_normal(
    standard_normal_sampler,
):
    result = estimate_mean(
        function=lambda x: x**2,
        sampler=standard_normal_sampler,
        samples=100_000,
        seed=42,
    )

    assert abs(result.value - 1.0) < 5 * result.standard_error


def test_estimate_mean_is_reproducible(uniform_sampler):
    first = estimate_mean(
        lambda x: x,
        uniform_sampler,
        samples=1000,
        seed=123,
    )

    second = estimate_mean(
        lambda x: x,
        uniform_sampler,
        samples=1000,
        seed=123,
    )

    assert first == second


@pytest.mark.parametrize("samples", [0, 1, -1])
def test_estimate_mean_rejects_invalid_sample_count(
    uniform_sampler, samples
):
    with pytest.raises(ValueError):
        estimate_mean(
            lambda x: x,
            uniform_sampler,
            samples=samples,
        )


def test_estimate_mean_rejects_wrong_output_shape():
    with pytest.raises(ValueError):
        estimate_mean(
            lambda x: x,
            lambda n, rng: rng.random(n + 1),
            samples=100,
            seed=42,
        )


def test_estimate_mean_rejects_nan_output():
    with pytest.raises(ValueError):
        estimate_mean(
            lambda x: np.full(len(x), np.nan),
            lambda n, rng: rng.random(n),
            samples=100,
        )


def test_estimate_mean_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        estimate_mean(
            lambda x: x,
            lambda n, rng: rng.random(n),
            samples=100,
            confidence=1.0,
        )


# Variance estimation

def test_estimate_variance_of_standard_normal(
    standard_normal_sampler,
):
    result = estimate_variance(
        function=lambda x: x,
        sampler=standard_normal_sampler,
        samples=200_000,
        seed=42,
    )

    assert abs(result.value - 1.0) < 5 * result.standard_error


def test_estimate_variance_of_constant_function(uniform_sampler):
    result = estimate_variance(
        function=lambda x: np.full_like(x, 5.0),
        sampler=uniform_sampler,
        samples=1000,
        seed=42,
    )

    assert result.value == pytest.approx(0.0)
    assert result.standard_error == pytest.approx(0.0)
    assert result.confidence_interval == pytest.approx((0.0, 0.0))


def test_estimate_variance_uses_sample_variance():
    values = np.array([1.0, 2.0, 3.0, 4.0])

    result = estimate_variance(
        function=lambda x: x,
        sampler=deterministic_sampler(values),
        samples=4,
    )

    assert result.value == pytest.approx(np.var(values, ddof=1))


@pytest.mark.parametrize("samples", [0, 1, -1])
def test_estimate_variance_rejects_invalid_samples(samples):
    with pytest.raises(ValueError):
        estimate_variance(
            lambda x: x,
            lambda n, rng: rng.random(n),
            samples=samples,
        )


def test_estimate_variance_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        estimate_variance(
            lambda x: x,
            lambda n, rng: rng.random(n),
            samples=100,
            confidence=0,
        )


# Probability estimation==

def test_probability_standard_normal_tail(
    standard_normal_sampler,
):
    result = estimate_probability(
        event=lambda x: x > 1.96,
        sampler=standard_normal_sampler,
        samples=300_000,
        seed=7,
    )

    assert abs(result.value - 0.025) < 5 * result.standard_error


def test_probability_of_always_true(uniform_sampler):
    result = estimate_probability(
        event=lambda x: x > -1,
        sampler=uniform_sampler,
        samples=1000,
        seed=42,
    )

    assert result.value == 1.0
    assert result.standard_error == 0.0

    lower, upper = result.confidence_interval
    assert lower < 1.0
    assert upper == 1.0


def test_probability_of_always_false(uniform_sampler):
    result = estimate_probability(
        event=lambda x: x > 2,
        sampler=uniform_sampler,
        samples=1000,
        seed=42,
    )

    assert result.value == 0.0
    assert result.standard_error == 0.0

    lower, upper = result.confidence_interval
    assert lower == 0.0
    assert upper > 0.0


def test_probability_accepts_boolean_output():
    result = estimate_probability(
        event=lambda x: x > 0.5,
        sampler=lambda n, rng: np.full(n, 0.75),
        samples=100,
    )

    assert result.value == 1.0


def test_probability_accepts_zero_one_output():
    result = estimate_probability(
        event=lambda x: np.ones(len(x)),
        sampler=lambda n, rng: rng.random(n),
        samples=100,
    )

    assert result.value == 1.0


@pytest.mark.parametrize(
    "event_output",
    [
        np.array([0, 1, 2, 0]),
        np.array([0.0, 0.5, 1.0, 0.0]),
        np.array(["yes", "no", "yes", "no"]),
    ],
)
def test_probability_rejects_invalid_event_values(event_output):
    with pytest.raises(ValueError):
        estimate_probability(
            event=lambda x: event_output,
            sampler=lambda n, rng: rng.random(n),
            samples=4,
        )


def test_probability_rejects_wrong_output_shape():
    with pytest.raises(ValueError):
        estimate_probability(
            event=lambda x: np.ones(len(x) + 1),
            sampler=lambda n, rng: rng.random(n),
            samples=100,
        )


@pytest.mark.parametrize("samples", [0, 1, -1])
def test_probability_rejects_invalid_samples(samples):
    with pytest.raises(ValueError):
        estimate_probability(
            lambda x: x > 0.5,
            lambda n, rng: rng.random(n),
            samples=samples,
        )


def test_probability_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        estimate_probability(
            lambda x: x > 0.5,
            lambda n, rng: rng.random(n),
            samples=100,
            confidence=1,
        )


# One-dimensional integration

def test_integrate_x_squared():
    result = integrate(
        lambda x: x**2,
        0.0,
        1.0,
        samples=200_000,
        seed=7,
    )

    assert abs(result.value - 1.0 / 3.0) < 5 * result.standard_error


def test_integrate_constant_function():
    result = integrate(
        lambda x: np.ones_like(x),
        2.0,
        5.0,
        samples=1000,
        seed=42,
    )

    assert result.value == pytest.approx(3.0)
    assert result.standard_error == pytest.approx(0.0)


def test_integrate_linear_function():
    result = integrate(
        lambda x: x,
        0.0,
        2.0,
        samples=200_000,
        seed=42,
    )

    assert abs(result.value - 2.0) < 5 * result.standard_error


@pytest.mark.parametrize(
    "lower, upper",
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (np.nan, 1.0),
        (0.0, np.inf),
        (-np.inf, 1.0),
    ],
)
def test_integrate_rejects_invalid_bounds(lower, upper):
    with pytest.raises(ValueError):
        integrate(
            lambda x: x,
            lower,
            upper,
            samples=100,
        )


# Multidimensional integration

def test_integrate_box_constant_function():
    result = integrate_box(
        function=lambda x: np.ones(x.shape[0]),
        lower=[0.0, 0.0],
        upper=[2.0, 3.0],
        samples=1000,
        seed=42,
    )

    assert result.value == pytest.approx(6.0)
    assert result.standard_error == pytest.approx(0.0)


def test_integrate_box_linear_function():
    # Integral of x + y over [0, 1] x [0, 1] = 1.
    result = integrate_box(
        function=lambda x: x[:, 0] + x[:, 1],
        lower=[0.0, 0.0],
        upper=[1.0, 1.0],
        samples=200_000,
        seed=42,
    )

    assert abs(result.value - 1.0) < 5 * result.standard_error


def test_integrate_box_three_dimensions():
    # Integral of 1 over [0, 1] x [0, 2] x [0, 3] = 6.
    result = integrate_box(
        function=lambda x: np.ones(x.shape[0]),
        lower=[0.0, 0.0, 0.0],
        upper=[1.0, 2.0, 3.0],
        samples=1000,
        seed=42,
    )

    assert result.value == pytest.approx(6.0)


def test_integrate_box_accepts_numpy_bounds():
    result = integrate_box(
        lambda x: np.ones(x.shape[0]),
        lower=np.array([0.0, 0.0]),
        upper=np.array([2.0, 2.0]),
        samples=1000,
        seed=42,
    )

    assert result.value == pytest.approx(4.0)


def test_integrate_box_rejects_empty_bounds():
    with pytest.raises(ValueError):
        integrate_box(lambda x: x, [], [], samples=100)


def test_integrate_box_rejects_different_shapes():
    with pytest.raises(ValueError):
        integrate_box(
            lambda x: x,
            lower=[0.0, 0.0],
            upper=[1.0],
            samples=100,
        )


def test_integrate_box_rejects_non_1d_bounds():
    with pytest.raises(ValueError):
        integrate_box(
            lambda x: x,
            lower=[[0.0, 0.0]],
            upper=[[1.0, 1.0]],
            samples=100,
        )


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
        integrate_box(
            lambda x: x,
            lower,
            upper,
            samples=100,
        )


@pytest.mark.parametrize("samples", [0, 1, -1, 2.5])
def test_integrate_box_rejects_invalid_sample_count(samples):
    with pytest.raises(ValueError):
        integrate_box(
            lambda x: x[:, 0],
            [0.0],
            [1.0],
            samples=samples,
        )


# SequentialMean

def test_sequential_mean_initial_state():
    estimator = SequentialMean()

    assert estimator.n == 0
    assert estimator.mean == 0.0
    assert estimator.M2 == 0.0


def test_sequential_mean_single_update():
    estimator = SequentialMean()

    estimator.update(np.array([1.0, 2.0, 3.0, 4.0]))

    assert estimator.n == 4
    assert estimator.mean == pytest.approx(2.5)
    assert estimator.variance == pytest.approx(
        np.var([1.0, 2.0, 3.0, 4.0], ddof=1)
    )


def test_sequential_mean_multiple_updates():
    estimator = SequentialMean()

    estimator.update(np.array([1.0, 2.0]))
    estimator.update(np.array([3.0, 4.0]))

    assert estimator.n == 4
    assert estimator.mean == pytest.approx(2.5)
    assert estimator.variance == pytest.approx(5.0 / 3.0)


def test_sequential_mean_matches_numpy():
    values = np.array([2.0, 5.0, 3.0, 8.0, 1.0, 4.0])

    estimator = SequentialMean()

    for value in values:
        estimator.update(value)

    assert estimator.mean == pytest.approx(np.mean(values))
    assert estimator.variance == pytest.approx(
        np.var(values, ddof=1)
    )


def test_sequential_mean_matches_different_batch_sizes():
    values = np.arange(1.0, 101.0)

    estimator = SequentialMean()

    estimator.update(values[:20])
    estimator.update(values[20:65])
    estimator.update(values[65:])

    assert estimator.mean == pytest.approx(np.mean(values))
    assert estimator.variance == pytest.approx(
        np.var(values, ddof=1)
    )


def test_sequential_mean_standard_error():
    estimator = SequentialMean()

    estimator.update(np.array([1.0, 2.0, 3.0, 4.0]))

    expected = np.sqrt(
        np.var([1.0, 2.0, 3.0, 4.0], ddof=1) / 4
    )

    assert estimator.standard_error == pytest.approx(expected)


def test_sequential_mean_result():
    estimator = SequentialMean()
    estimator.update(np.array([1.0, 2.0, 3.0, 4.0]))

    result = estimator.result()

    assert isinstance(result, Estimate)
    assert result.value == pytest.approx(2.5)
    assert result.samples == 4
    assert result.standard_error > 0

    lower, upper = result.confidence_interval
    assert lower < result.value < upper


def test_sequential_mean_constant_values():
    estimator = SequentialMean()

    estimator.update(np.array([5.0, 5.0, 5.0]))

    assert estimator.mean == pytest.approx(5.0)
    assert estimator.variance == pytest.approx(0.0)
    assert estimator.standard_error == pytest.approx(0.0)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1])
def test_sequential_mean_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        SequentialMean(confidence=confidence)


def test_sequential_mean_rejects_empty_batch():
    estimator = SequentialMean()

    with pytest.raises(ValueError, match="empty batch"):
        estimator.update(np.array([]))


def test_sequential_mean_rejects_multidimensional_batch():
    estimator = SequentialMean()

    with pytest.raises(ValueError, match="one-dimensional"):
        estimator.update(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_sequential_mean_rejects_non_numeric_values():
    estimator = SequentialMean()

    with pytest.raises(ValueError, match="numeric"):
        estimator.update(np.array(["a", "b"]))


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([1.0, -np.inf]),
    ],
)
def test_sequential_mean_rejects_non_finite_values(values):
    estimator = SequentialMean()

    with pytest.raises(ValueError, match="finite"):
        estimator.update(values)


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
    estimator = SequentialMean()
    estimator.update(1.0)

    with pytest.raises(ValueError):
        estimator.result()


def test_sequential_mean_empty_result_requires_samples():
    estimator = SequentialMean()

    with pytest.raises(ValueError):
        estimator.result()
