"""Tests for Monte Carlo convergence diagnostics."""

import numpy as np
import pytest

from montecarlo.simulation.convergence import (
    check_running_mean_stability,
    confidence_interval_evolution,
    gelman_rubin,
    running_mean,
    running_standard_error,
    running_variance,
)


# running_mean


def test_running_mean_returns_cumulative_means():
    values = np.array([2.0, 4.0, 6.0, 8.0])

    result = running_mean(values)

    np.testing.assert_allclose(result, [2.0, 3.0, 4.0, 5.0])


def test_running_mean_returns_one_value_per_input():
    values = np.array([1.0, 3.0, 5.0])

    result = running_mean(values)

    assert result.shape == values.shape


def test_running_mean_handles_negative_values():
    values = np.array([-2.0, -4.0, 6.0])

    result = running_mean(values)

    np.testing.assert_allclose(result, [-2.0, -3.0, 0.0])


def test_running_mean_handles_constant_values():
    values = np.full(5, 7.0)

    result = running_mean(values)

    np.testing.assert_allclose(result, np.full(5, 7.0))


def test_running_mean_accepts_list_input():
    result = running_mean([1, 2, 3])

    np.testing.assert_allclose(result, [1.0, 1.5, 2.0])


def test_running_mean_rejects_multidimensional_input():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="1D array"):
        running_mean(values)


def test_running_mean_empty_input_returns_empty_array():
    result = running_mean(np.array([]))

    assert result.shape == (0,)


# running_variance


def test_running_variance_matches_cumulative_sample_variance():
    values = np.array([1.0, 2.0, 4.0, 8.0])

    result = running_variance(values)

    expected = np.array([
        0.0,
        np.var(values[:2], ddof=1),
        np.var(values[:3], ddof=1),
        np.var(values[:4], ddof=1),
    ])
    np.testing.assert_allclose(result, expected)


def test_running_variance_first_value_is_zero():
    result = running_variance(np.array([10.0, 20.0, 30.0]))

    assert result[0] == 0.0


def test_running_variance_of_constant_values_is_zero():
    result = running_variance(np.full(5, 3.5))

    np.testing.assert_allclose(result, np.zeros(5), atol=1e-14)


def test_running_variance_handles_negative_values():
    values = np.array([-3.0, -1.0, 2.0, 5.0])

    result = running_variance(values)

    for index in range(1, len(values)):
        expected = np.var(values[: index + 1], ddof=1)
        assert result[index] == pytest.approx(expected)


def test_running_variance_rejects_multidimensional_input():
    with pytest.raises(ValueError, match="1D array"):
        running_variance(np.ones((2, 2)))


# running_standard_error


def test_running_standard_error_matches_sample_variance_formula():
    values = np.array([1.0, 2.0, 4.0, 8.0])

    result = running_standard_error(values)

    expected = np.array([
        0.0,
        np.sqrt(np.var(values[:2], ddof=1) / 2),
        np.sqrt(np.var(values[:3], ddof=1) / 3),
        np.sqrt(np.var(values[:4], ddof=1) / 4),
    ])
    np.testing.assert_allclose(result, expected)


def test_running_standard_error_first_value_is_zero():
    result = running_standard_error(np.array([2.0, 4.0, 6.0]))

    assert result[0] == 0.0


def test_running_standard_error_of_constant_values_is_zero():
    result = running_standard_error(np.full(10, 12.0))

    np.testing.assert_allclose(result, np.zeros(10), atol=1e-14)


def test_running_standard_error_rejects_multidimensional_input():
    with pytest.raises(ValueError, match="1D array"):
        running_standard_error(np.ones((2, 2)))


# confidence_interval_evolution


def test_confidence_interval_evolution_returns_two_arrays():
    values = np.array([1.0, 2.0, 3.0, 4.0])

    lower, upper = confidence_interval_evolution(values)

    assert lower.shape == values.shape
    assert upper.shape == values.shape


def test_confidence_interval_first_bounds_equal_first_observation():
    values = np.array([7.5, 8.0, 9.0])

    lower, upper = confidence_interval_evolution(values)

    assert lower[0] == pytest.approx(7.5)
    assert upper[0] == pytest.approx(7.5)


def test_confidence_interval_contains_running_mean():
    values = np.array([1.0, 4.0, 2.0, 5.0, 3.0])

    lower, upper = confidence_interval_evolution(values)
    means = running_mean(values)

    assert np.all(lower <= means)
    assert np.all(means <= upper)


def test_confidence_interval_width_is_nonnegative():
    values = np.array([2.0, 5.0, 1.0, 7.0, 3.0])

    lower, upper = confidence_interval_evolution(values)

    assert np.all(lower <= upper)


def test_higher_confidence_level_produces_wider_or_equal_intervals():
    values = np.array([1.0, 4.0, 2.0, 5.0, 3.0, 8.0])

    lower_90, upper_90 = confidence_interval_evolution(
        values, confidence=0.90
    )
    lower_99, upper_99 = confidence_interval_evolution(
        values, confidence=0.99
    )

    width_90 = upper_90 - lower_90
    width_99 = upper_99 - lower_99

    assert np.all(width_99 >= width_90)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.1])
def test_confidence_interval_rejects_out_of_range_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        confidence_interval_evolution(np.array([1.0, 2.0]), confidence)


def test_confidence_interval_rejects_nan_confidence():
    with pytest.raises(ValueError):
        confidence_interval_evolution(
            np.array([1.0, 2.0]), confidence=float("nan")
        )


def test_confidence_interval_rejects_infinite_confidence():
    with pytest.raises(ValueError):
        confidence_interval_evolution(
            np.array([1.0, 2.0]), confidence=float("inf")
        )


# check_running_mean_stability


def test_stability_returns_false_when_there_are_too_few_values():
    values = np.ones(19)

    assert not check_running_mean_stability(values, window=10)


def test_stability_returns_true_for_constant_values():
    values = np.full(20, 5.0)

    assert check_running_mean_stability(values, window=10)


def test_stability_returns_true_for_identical_window_means():
    values = np.concatenate([np.ones(10), np.ones(10) * 1.005])

    assert check_running_mean_stability(
        values,
        rel_tolerance=0.01,
        abs_tolerance=1e-6,
        window=10,
    )


def test_stability_returns_false_for_large_mean_shift():
    values = np.concatenate([np.zeros(10), np.full(10, 10.0)])

    assert not check_running_mean_stability(
        values,
        rel_tolerance=0.01,
        abs_tolerance=1e-6,
        window=10,
    )


def test_stability_uses_absolute_tolerance_near_zero():
    values = np.concatenate([
        np.full(10, 1e-9),
        np.full(10, 2e-9),
    ])

    assert check_running_mean_stability(
        values,
        rel_tolerance=0.01,
        abs_tolerance=2e-9,
        window=10,
    )


def test_stability_can_be_disabled_by_tight_tolerances():
    values = np.concatenate([np.ones(10), np.full(10, 1.1)])

    assert not check_running_mean_stability(
        values,
        rel_tolerance=1e-4,
        abs_tolerance=1e-8,
        window=10,
    )


def test_stability_uses_only_the_last_two_windows():
    values = np.concatenate([
        np.full(50, 1000.0),
        np.full(10, 2.0),
        np.full(10, 2.0),
    ])

    assert check_running_mean_stability(values, window=10)


def test_stability_returns_a_boolean():
    values = np.ones(20)

    result = check_running_mean_stability(values, window=10)

    assert isinstance(result, bool)


# gelman_rubin


def test_gelman_rubin_returns_one_for_identical_constant_chains():
    chains = np.full((4, 100), 3.0)

    assert gelman_rubin(chains) == pytest.approx(1.0)


def test_gelman_rubin_returns_infinity_for_different_constant_chains():
    chains = np.array([
        np.full(100, 0.0),
        np.full(100, 5.0),
    ])

    assert gelman_rubin(chains) == float("inf")


def test_gelman_rubin_is_finite_for_varying_chains():
    rng = np.random.default_rng(123)
    chains = rng.normal(size=(4, 1000))

    result = gelman_rubin(chains)

    assert np.isfinite(result)
    assert result >= 0.0


def test_gelman_rubin_is_close_to_one_for_similar_well_mixed_chains():
    rng = np.random.default_rng(321)
    chains = rng.normal(loc=0.0, scale=1.0, size=(4, 10_000))

    result = gelman_rubin(chains)

    assert result == pytest.approx(1.0, abs=0.03)


def test_gelman_rubin_detects_chains_with_different_means():
    rng = np.random.default_rng(99)
    chains = np.array([
        rng.normal(loc=-5.0, scale=1.0, size=1000),
        rng.normal(loc=5.0, scale=1.0, size=1000),
        rng.normal(loc=0.0, scale=1.0, size=1000),
    ])

    assert gelman_rubin(chains) > 1.05


def test_gelman_rubin_is_invariant_to_common_location_shift():
    rng = np.random.default_rng(1234)
    chains = rng.normal(size=(4, 500))

    original = gelman_rubin(chains)
    shifted = gelman_rubin(chains + 100.0)

    assert shifted == pytest.approx(original, rel=1e-10, abs=1e-10)


def test_gelman_rubin_is_invariant_to_nonzero_scale_change():
    rng = np.random.default_rng(5678)
    chains = rng.normal(size=(4, 500))

    original = gelman_rubin(chains)
    scaled = gelman_rubin(chains * 7.0)

    assert scaled == pytest.approx(original, rel=1e-10, abs=1e-10)


def test_gelman_rubin_accepts_list_input():
    chains = [
        [1.0, 2.0, 1.5, 2.5],
        [1.2, 1.8, 2.2, 2.0],
    ]

    result = gelman_rubin(chains)

    assert np.isfinite(result)


def test_gelman_rubin_rejects_one_dimensional_input():
    with pytest.raises(ValueError, match="2D array"):
        gelman_rubin(np.array([1.0, 2.0, 3.0]))


@pytest.mark.parametrize(
    "chains",
    [
        np.ones((1, 10)),
        np.ones((4, 1)),
        np.ones((1, 1)),
    ],
)
def test_gelman_rubin_requires_at_least_two_chains_and_samples(chains):
    with pytest.raises(ValueError, match="at least 2 chains"):
        gelman_rubin(chains)


def test_gelman_rubin_accepts_exactly_two_chains_and_two_samples():
    chains = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
    ])

    result = gelman_rubin(chains)

    assert np.isfinite(result)


# Cross-function consistency


def test_running_mean_matches_numpy_cumulative_mean():
    values = np.array([2.0, -1.0, 4.0, 8.0, 3.0])

    expected = np.array([
        np.mean(values[: index + 1])
        for index in range(len(values))
    ])

    np.testing.assert_allclose(running_mean(values), expected)


def test_running_variance_final_value_matches_numpy_sample_variance():
    values = np.array([2.0, -1.0, 4.0, 8.0, 3.0])

    result = running_variance(values)

    assert result[-1] == pytest.approx(np.var(values, ddof=1))


def test_running_standard_error_final_value_matches_numpy_formula():
    values = np.array([2.0, -1.0, 4.0, 8.0, 3.0])

    result = running_standard_error(values)

    expected = np.std(values, ddof=1) / np.sqrt(len(values))
    assert result[-1] == pytest.approx(expected)
