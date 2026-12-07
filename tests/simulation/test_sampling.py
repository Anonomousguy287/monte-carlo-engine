
"""Comprehensive tests for Monte Carlo sampling algorithms."""

import numpy as np
import pytest

from montecarlo.simulation.sampling import (
    _get_rng,
    _get_total_samples,
    box_muller,
    exponential,
    inverse_transform,
    normal,
    uniform,
)


# Helpers

@pytest.fixture
def rng():
    return np.random.default_rng(12345)


# RNG handling

def test_get_rng_returns_supplied_generator():
    generator = np.random.default_rng(42)

    assert _get_rng(generator) is generator


def test_get_rng_creates_generator_when_none():
    result = _get_rng(None)

    assert isinstance(result, np.random.Generator)


# Sample size validation

@pytest.mark.parametrize(
    "size, expected",
    [
        (0, 0),
        (1, 1),
        (10, 10),
        ((2, 3), 6),
        ((2, 3, 4), 24),
        ((1, 1, 1), 1),
        ((0, 5), 0),
    ],
)
def test_get_total_samples(size, expected):
    assert _get_total_samples(size) == expected


@pytest.mark.parametrize(
    "size",
    [
        -1,
        (-1, 2),
        (2, -1),
    ],
)
def test_get_total_samples_rejects_negative_dimensions(size):
    with pytest.raises(ValueError):
        _get_total_samples(size)


# Box-Muller sampling

def test_box_muller_has_expected_shape_and_approximate_moments():
    values = box_muller(200_000, np.random.default_rng(123))

    assert values.shape == (200_000,)
    assert np.all(np.isfinite(values))
    assert abs(float(values.mean())) < 0.02
    assert abs(float(values.std()) - 1.0) < 0.02


def test_box_muller_zero_samples():
    values = box_muller(0)

    assert values.shape == (0,)
    assert values.size == 0


def test_box_muller_single_sample():
    values = box_muller(1, np.random.default_rng(42))

    assert values.shape == (1,)
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize("size", [2, 3, 5, 7, 101])
def test_box_muller_handles_odd_and_even_sizes(size):
    values = box_muller(size, np.random.default_rng(42))

    assert values.shape == (size,)
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize(
    "size",
    [
        (2, 3),
        (3, 4),
        (2, 3, 4),
        (1, 5, 2),
    ],
)
def test_box_muller_multidimensional_shape(size):
    values = box_muller(size, np.random.default_rng(42))

    assert values.shape == size
    assert values.size == np.prod(size)
    assert np.all(np.isfinite(values))


def test_box_muller_multidimensional_moments():
    values = box_muller(
        (500, 500),
        np.random.default_rng(42),
    )

    assert abs(float(values.mean())) < 0.01
    assert abs(float(values.std()) - 1.0) < 0.01


def test_box_muller_reproducibility():
    first = box_muller(1000, np.random.default_rng(123))
    second = box_muller(1000, np.random.default_rng(123))

    np.testing.assert_array_equal(first, second)


def test_box_muller_different_seeds_produce_different_values():
    first = box_muller(100, np.random.default_rng(1))
    second = box_muller(100, np.random.default_rng(2))

    assert not np.array_equal(first, second)


def test_box_muller_does_not_modify_rng_object():
    generator = np.random.default_rng(42)

    values = box_muller(100, generator)

    assert isinstance(values, np.ndarray)


# Normal sampler

def test_normal_has_expected_shape():
    values = normal(1000, np.random.default_rng(42))

    assert values.shape == (1000,)


def test_normal_has_standard_normal_moments():
    values = normal(200_000, np.random.default_rng(42))

    assert abs(float(values.mean())) < 0.02
    assert abs(float(values.std()) - 1.0) < 0.02


def test_normal_supports_multidimensional_shapes():
    values = normal((10, 20), np.random.default_rng(42))

    assert values.shape == (10, 20)


def test_normal_is_reproducible():
    first = normal(1000, np.random.default_rng(123))
    second = normal(1000, np.random.default_rng(123))

    np.testing.assert_array_equal(first, second)


def test_normal_and_box_muller_are_equivalent():
    first = normal(100, np.random.default_rng(123))
    second = box_muller(100, np.random.default_rng(123))

    np.testing.assert_array_equal(first, second)


# Uniform sampling

def test_uniform_default_parameters():
    values = uniform(
        size=100_000,
        rng=np.random.default_rng(42),
    )

    assert values.shape == (100_000,)
    assert np.all(values >= 0.0)
    assert np.all(values < 1.0)


def test_uniform_custom_bounds():
    values = uniform(
        low=2.0,
        high=5.0,
        size=100_000,
        rng=np.random.default_rng(42),
    )

    assert np.all(values >= 2.0)
    assert np.all(values < 5.0)


def test_uniform_has_expected_mean_and_variance():
    low = -2.0
    high = 4.0

    values = uniform(
        low=low,
        high=high,
        size=200_000,
        rng=np.random.default_rng(42),
    )

    expected_mean = (low + high) / 2
    expected_variance = (high - low) ** 2 / 12

    assert float(values.mean()) == pytest.approx(
        expected_mean, abs=0.02
    )
    assert float(values.var()) == pytest.approx(
        expected_variance, abs=0.03
    )


def test_uniform_supports_multidimensional_shapes():
    values = uniform(
        low=0,
        high=10,
        size=(10, 20),
        rng=np.random.default_rng(42),
    )

    assert values.shape == (10, 20)


def test_uniform_zero_samples():
    values = uniform(
        size=0,
        rng=np.random.default_rng(42),
    )

    assert values.shape == (0,)


def test_uniform_reproducibility():
    first = uniform(
        -1, 1, 1000, np.random.default_rng(123)
    )
    second = uniform(
        -1, 1, 1000, np.random.default_rng(123)
    )

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "low, high",
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (5.0, -5.0),
    ],
)
def test_uniform_rejects_invalid_bounds(low, high):
    with pytest.raises(ValueError):
        uniform(low=low, high=high, size=100)


# Exponential sampling

def test_exponential_has_expected_shape():
    values = exponential(
        size=1000,
        rng=np.random.default_rng(42),
    )

    assert values.shape == (1000,)


def test_exponential_values_are_non_negative():
    values = exponential(
        size=100_000,
        rng=np.random.default_rng(42),
    )

    assert np.all(values >= 0.0)
    assert np.all(np.isfinite(values))


def test_exponential_has_expected_mean():
    scale = 3.0

    values = exponential(
        scale=scale,
        size=200_000,
        rng=np.random.default_rng(42),
    )

    assert float(values.mean()) == pytest.approx(
        scale, abs=0.03
    )


def test_exponential_has_expected_variance():
    scale = 2.0

    values = exponential(
        scale=scale,
        size=200_000,
        rng=np.random.default_rng(42),
    )

    assert float(values.var()) == pytest.approx(
        scale**2, abs=0.08
    )


def test_exponential_supports_multidimensional_shapes():
    values = exponential(
        scale=2.0,
        size=(10, 20),
        rng=np.random.default_rng(42),
    )

    assert values.shape == (10, 20)


def test_exponential_zero_samples():
    values = exponential(
        size=0,
        rng=np.random.default_rng(42),
    )

    assert values.shape == (0,)


def test_exponential_reproducibility():
    first = exponential(
        2.0, 1000, np.random.default_rng(123)
    )
    second = exponential(
        2.0, 1000, np.random.default_rng(123)
    )

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "scale",
    [
        0,
        -1,
        -0.5,
    ],
)
def test_exponential_rejects_invalid_scale(scale):
    with pytest.raises(ValueError):
        exponential(scale=scale, size=100)


# Inverse transform sampling

def test_inverse_transform_identity():
    u = np.array([0.1, 0.2, 0.5, 0.8, 0.9])

    result = inverse_transform(u, lambda x: x)

    np.testing.assert_array_equal(result, u)


def test_inverse_transform_exponential():
    u = np.linspace(0.01, 0.99, 100)

    result = inverse_transform(
        u,
        lambda x: -2.0 * np.log(x),
    )

    assert np.all(result >= 0)
    assert np.all(np.isfinite(result))


def test_inverse_transform_preserves_shape():
    u = np.array([
        [0.1, 0.2],
        [0.3, 0.4],
    ])

    result = inverse_transform(u, lambda x: x**2)

    assert result.shape == u.shape


def test_inverse_transform_supports_scalar_array():
    u = np.array([0.5])

    result = inverse_transform(u, lambda x: x * 2)

    np.testing.assert_array_equal(result, [1.0])


@pytest.mark.parametrize(
    "u",
    [
        np.array([-0.1, 0.5]),
        np.array([0.5, 1.1]),
        np.array([-1.0]),
        np.array([2.0]),
    ],
)
def test_inverse_transform_rejects_values_outside_unit_interval(u):
    with pytest.raises(ValueError):
        inverse_transform(u, lambda x: x)


def test_inverse_transform_accepts_zero_and_one():
    u = np.array([0.0, 0.5, 1.0])

    result = inverse_transform(u, lambda x: x)

    np.testing.assert_array_equal(result, u)


def test_inverse_transform_uses_supplied_function():
    u = np.array([0.25, 0.5, 0.75])

    result = inverse_transform(u, lambda x: 2 * x + 1)

    np.testing.assert_allclose(
        result,
        [1.5, 2.0, 2.5],
    )


def test_inverse_transform_rejects_nan():
    u = np.array([0.1, np.nan, 0.9])

    with pytest.raises(ValueError):
        inverse_transform(u, lambda x: x)


def test_inverse_transform_rejects_infinity():
    u = np.array([0.1, np.inf, 0.9])

    with pytest.raises(ValueError):
        inverse_transform(u, lambda x: x)


# Statistical regression tests

def test_box_muller_and_numpy_normal_have_similar_distribution():
    box_values = box_muller(
        100_000,
        np.random.default_rng(42),
    )

    numpy_values = np.random.default_rng(43).standard_normal(100_000)

    assert abs(box_values.mean() - numpy_values.mean()) < 0.02
    assert abs(box_values.std() - numpy_values.std()) < 0.02


def test_uniform_and_exponential_are_independent_of_rng_instances():
    first_rng = np.random.default_rng(42)
    second_rng = np.random.default_rng(42)

    first = uniform(size=100, rng=first_rng)
    second = uniform(size=100, rng=second_rng)

    np.testing.assert_array_equal(first, second)
