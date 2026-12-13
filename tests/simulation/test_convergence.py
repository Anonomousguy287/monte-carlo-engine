
"""Tests for Monte Carlo convergence diagnostics."""

import numpy as np
import pytest

from montecarlo.simulation.convergence import (
    check_repeatability,
    check_running_mean_stability,
    compare_variance_reduction,
    confidence_interval_evolution,
    convergence_rate,
    error_vs_sample_size,
    gelman_rubin,
    running_mean,
    running_standard_error,
    running_variance,
)


# running_mean

def test_running_mean_returns_cumulative_means():
    result = running_mean([2.0, 4.0, 6.0, 8.0])
    np.testing.assert_allclose(result, [2.0, 3.0, 4.0, 5.0])


def test_running_mean_returns_one_value_per_input():
    values = np.array([1.0, 3.0, 5.0])
    assert running_mean(values).shape == values.shape


def test_running_mean_handles_negative_values():
    np.testing.assert_allclose(
        running_mean([-2.0, -4.0, 6.0]),
        [-2.0, -3.0, 0.0],
    )


def test_running_mean_handles_constant_values():
    np.testing.assert_allclose(
        running_mean(np.full(5, 7.0)),
        np.full(5, 7.0),
    )


def test_running_mean_accepts_list_input():
    np.testing.assert_allclose(running_mean([1, 2, 3]), [1.0, 1.5, 2.0])


def test_running_mean_rejects_multidimensional_input():
    with pytest.raises(ValueError, match="1D array"):
        running_mean(np.ones((2, 2)))


def test_running_mean_empty_input_returns_empty_array():
    result = running_mean([])
    assert result.shape == (0,)


def test_running_mean_single_value():
    np.testing.assert_allclose(running_mean([5.0]), [5.0])


def test_running_mean_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        running_mean([1.0, np.nan, 3.0])


def test_running_mean_rejects_infinity():
    with pytest.raises(ValueError, match="finite"):
        running_mean([1.0, np.inf, 3.0])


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
    result = running_variance([10.0, 20.0, 30.0])
    assert result[0] == 0.0


def test_running_variance_of_constant_values_is_zero():
    np.testing.assert_allclose(
        running_variance(np.full(5, 3.5)),
        np.zeros(5),
        atol=1e-14,
    )


def test_running_variance_handles_negative_values():
    values = np.array([-3.0, -1.0, 2.0, 5.0])
    result = running_variance(values)

    for index in range(1, len(values)):
        expected = np.var(values[:index + 1], ddof=1)
        assert result[index] == pytest.approx(expected)


def test_running_variance_rejects_multidimensional_input():
    with pytest.raises(ValueError, match="1D array"):
        running_variance(np.ones((2, 2)))


def test_running_variance_empty_input_returns_empty_array():
    assert running_variance([]).shape == (0,)


def test_running_variance_single_value_returns_zero():
    np.testing.assert_array_equal(running_variance([5.0]), [0.0])


def test_running_variance_accepts_list_input():
    result = running_variance([1.0, 2.0, 3.0])
    assert result[-1] == pytest.approx(1.0)


def test_running_variance_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        running_variance([1.0, np.nan, 3.0])


def test_running_variance_is_numerically_stable_for_large_values():
    values = 1e12 + np.array([1.0, 2.0, 3.0, 4.0])
    result = running_variance(values)

    assert result[-1] == pytest.approx(np.var(values, ddof=1))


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
    assert running_standard_error([2.0, 4.0, 6.0])[0] == 0.0


def test_running_standard_error_of_constant_values_is_zero():
    np.testing.assert_allclose(
        running_standard_error(np.full(10, 12.0)),
        np.zeros(10),
        atol=1e-14,
    )


def test_running_standard_error_rejects_multidimensional_input():
    with pytest.raises(ValueError, match="1D array"):
        running_standard_error(np.ones((2, 2)))


def test_running_standard_error_empty_input_returns_empty_array():
    assert running_standard_error([]).shape == (0,)


def test_running_standard_error_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        running_standard_error([1.0, np.inf, 3.0])


# confidence_interval_evolution

def test_confidence_interval_returns_two_arrays():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    lower, upper = confidence_interval_evolution(values)

    assert lower.shape == values.shape
    assert upper.shape == values.shape


def test_confidence_interval_first_bounds_equal_first_observation():
    lower, upper = confidence_interval_evolution([7.5, 8.0, 9.0])

    assert lower[0] == pytest.approx(7.5)
    assert upper[0] == pytest.approx(7.5)


def test_confidence_interval_contains_running_mean():
    values = np.array([1.0, 4.0, 2.0, 5.0, 3.0])
    lower, upper = confidence_interval_evolution(values)
    means = running_mean(values)

    assert np.all(lower <= means)
    assert np.all(means <= upper)


def test_confidence_interval_width_is_nonnegative():
    lower, upper = confidence_interval_evolution([2.0, 5.0, 1.0, 7.0])
    assert np.all(lower <= upper)


def test_higher_confidence_level_produces_wider_intervals():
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
def test_confidence_interval_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        confidence_interval_evolution([1.0, 2.0], confidence)


@pytest.mark.parametrize("confidence", [np.nan, np.inf, -np.inf])
def test_confidence_interval_rejects_non_finite_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        confidence_interval_evolution([1.0, 2.0], confidence)


def test_confidence_interval_handles_empty_input():
    lower, upper = confidence_interval_evolution([])

    assert lower.shape == (0,)
    assert upper.shape == (0,)


def test_confidence_interval_handles_single_observation():
    lower, upper = confidence_interval_evolution([5.0])

    np.testing.assert_allclose(lower, [5.0])
    np.testing.assert_allclose(upper, [5.0])


def test_confidence_interval_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        confidence_interval_evolution([1.0, np.inf, 3.0])


# check_running_mean_stability

def test_stability_returns_false_with_too_few_values():
    assert not check_running_mean_stability(np.ones(19), window=10)


def test_stability_returns_true_for_constant_values():
    assert check_running_mean_stability(np.full(20, 5.0), window=10)


def test_stability_returns_true_for_similar_window_means():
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


def test_stability_uses_only_last_two_windows():
    values = np.concatenate([
        np.full(50, 1000.0),
        np.full(10, 2.0),
        np.full(10, 2.0),
    ])

    assert check_running_mean_stability(values, window=10)


def test_stability_returns_boolean():
    result = check_running_mean_stability(np.ones(20), window=10)
    assert isinstance(result, bool)


def test_stability_rejects_negative_relative_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        check_running_mean_stability(
            np.ones(20),
            rel_tolerance=-0.1,
            window=10,
        )


def test_stability_rejects_negative_absolute_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        check_running_mean_stability(
            np.ones(20),
            abs_tolerance=-0.1,
            window=10,
        )


def test_stability_rejects_zero_window():
    with pytest.raises(ValueError, match="at least 1"):
        check_running_mean_stability(np.ones(20), window=0)


def test_stability_rejects_negative_window():
    with pytest.raises(ValueError, match="at least 1"):
        check_running_mean_stability(np.ones(20), window=-1)


def test_stability_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        check_running_mean_stability(
            [1.0, np.nan, 3.0],
            window=1,
        )


# convergence_rate

def test_convergence_rate_returns_standard_monte_carlo_rate():
    sample_sizes = np.array([100, 1000, 10000, 100000])
    errors = 1 / np.sqrt(sample_sizes)

    assert convergence_rate(sample_sizes, errors) == pytest.approx(0.5)


def test_convergence_rate_returns_inverse_sample_rate():
    sample_sizes = np.array([10, 100, 1000, 10000])
    errors = 1 / sample_sizes

    assert convergence_rate(sample_sizes, errors) == pytest.approx(1.0)


def test_convergence_rate_detects_quarter_power_rate():
    sample_sizes = np.array([100, 1000, 10000, 100000])
    errors = sample_sizes ** -0.25

    assert convergence_rate(sample_sizes, errors) == pytest.approx(0.25)


def test_convergence_rate_is_invariant_to_error_scaling():
    sizes = np.array([100, 1000, 10000])
    errors = 1 / np.sqrt(sizes)

    original = convergence_rate(sizes, errors)
    scaled = convergence_rate(sizes, errors * 10)

    assert scaled == pytest.approx(original)


def test_convergence_rate_accepts_list_inputs():
    result = convergence_rate([10, 100, 1000], [0.1, 0.01, 0.001])
    assert result == pytest.approx(1.0)


def test_convergence_rate_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        convergence_rate([10, 100, 1000], [1.0, 0.5])


def test_convergence_rate_requires_two_observations():
    with pytest.raises(ValueError, match="At least two"):
        convergence_rate([100], [0.1])


@pytest.mark.parametrize(
    "sizes",
    [
        [0, 10],
        [-10, 10],
    ],
)
def test_convergence_rate_rejects_non_positive_sample_sizes(sizes):
    with pytest.raises(ValueError, match="positive"):
        convergence_rate(sizes, [1.0, 0.5])


@pytest.mark.parametrize(
    "errors",
    [
        [0.0, 0.5],
        [-1.0, 0.5],
    ],
)
def test_convergence_rate_rejects_non_positive_errors(errors):
    with pytest.raises(ValueError, match="positive"):
        convergence_rate([10, 100], errors)


def test_convergence_rate_rejects_multidimensional_input():
    with pytest.raises(ValueError, match="1D array"):
        convergence_rate([[10, 100]], [1.0, 0.5])


def test_convergence_rate_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        convergence_rate([10, 100, np.inf], [1.0, 0.5, 0.25])


def test_convergence_rate_rejects_nan_errors():
    with pytest.raises(ValueError, match="finite"):
        convergence_rate([10, 100], [1.0, np.nan])


# error_vs_sample_size

def test_error_vs_sample_size_returns_expected_errors():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    sizes, errors = error_vs_sample_size(
        values,
        true_value=3.0,
        sample_sizes=[1, 2, 3, 4, 5],
    )

    np.testing.assert_array_equal(sizes, [1, 2, 3, 4, 5])
    np.testing.assert_allclose(errors, [2.0, 1.5, 1.0, 0.5, 0.0])


def test_error_vs_sample_size_returns_absolute_errors():
    sizes, errors = error_vs_sample_size(
        [-2.0, -4.0, -6.0],
        true_value=0.0,
    )

    assert np.all(errors >= 0)


def test_error_vs_sample_size_generates_automatic_sample_sizes():
    values = np.arange(1, 101, dtype=float)

    sizes, errors = error_vs_sample_size(values, true_value=50.5)

    assert len(sizes) > 0
    assert len(sizes) == len(errors)
    assert sizes[0] == 1
    assert sizes[-1] == 100
    assert np.all(np.diff(sizes) > 0)


def test_error_vs_sample_size_accepts_custom_sample_sizes():
    values = np.arange(1, 11, dtype=float)
    requested_sizes = np.array([2, 5, 10])

    sizes, errors = error_vs_sample_size(
        values,
        true_value=5.5,
        sample_sizes=requested_sizes,
    )

    np.testing.assert_array_equal(sizes, requested_sizes)
    np.testing.assert_allclose(errors, [4.0, 2.5, 0.0])


def test_error_vs_sample_size_returns_zero_for_exact_estimate():
    sizes, errors = error_vs_sample_size(
        np.full(10, 5.0),
        true_value=5.0,
    )

    np.testing.assert_allclose(errors, np.zeros(len(sizes)))


def test_error_vs_sample_size_rejects_empty_values():
    with pytest.raises(ValueError, match="empty"):
        error_vs_sample_size([], true_value=0.0)


@pytest.mark.parametrize(
    "sizes",
    [
        [0, 5],
        [-1, 5],
        [1, 11],
    ],
)
def test_error_vs_sample_size_rejects_out_of_range_sizes(sizes):
    with pytest.raises(ValueError, match="between 1"):
        error_vs_sample_size(
            np.arange(1, 11),
            true_value=5.0,
            sample_sizes=sizes,
        )


def test_error_vs_sample_size_rejects_duplicate_sizes():
    with pytest.raises(ValueError, match="strictly increasing"):
        error_vs_sample_size(
            np.arange(1, 11),
            true_value=5.0,
            sample_sizes=[2, 2, 5],
        )


def test_error_vs_sample_size_rejects_unsorted_sizes():
    with pytest.raises(ValueError, match="strictly increasing"):
        error_vs_sample_size(
            np.arange(1, 11),
            true_value=5.0,
            sample_sizes=[5, 2, 8],
        )


def test_error_vs_sample_size_rejects_non_finite_true_value():
    with pytest.raises(ValueError, match="finite"):
        error_vs_sample_size(np.arange(1, 11), true_value=np.nan)


def test_error_vs_sample_size_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        error_vs_sample_size([1.0, 2.0, np.inf], true_value=2.0)


def test_error_vs_sample_size_rejects_multidimensional_values():
    with pytest.raises(ValueError, match="1D array"):
        error_vs_sample_size(np.ones((2, 2)), true_value=1.0)


# compare_variance_reduction

def test_variance_reduction_returns_variance_for_each_method():
    estimates = {
        "standard": [1.0, 2.0, 3.0, 4.0],
        "antithetic": [1.9, 2.1, 2.0, 2.05],
    }

    result = compare_variance_reduction(estimates)

    assert set(result) == {"standard", "antithetic"}

    assert result["standard"] == pytest.approx(
        np.var(estimates["standard"], ddof=1)
    )

    assert result["antithetic"] == pytest.approx(
        np.var(estimates["antithetic"], ddof=1)
    )


def test_variance_reduction_identifies_lower_variance_method():
    estimates = {
        "standard": [1.0, 2.0, 3.0, 4.0],
        "reduced": [1.9, 2.1, 2.0, 2.05],
    }

    result = compare_variance_reduction(estimates)
    assert result["reduced"] < result["standard"]


def test_variance_reduction_handles_constant_estimates():
    result = compare_variance_reduction({
        "constant": np.full(10, 5.0),
    })

    assert result["constant"] == pytest.approx(0.0)


def test_variance_reduction_accepts_list_inputs():
    result = compare_variance_reduction({
        "method_a": [1.0, 2.0, 3.0],
        "method_b": [2.0, 2.1, 1.9],
    })

    assert result["method_a"] > result["method_b"]


def test_variance_reduction_rejects_empty_mapping():
    with pytest.raises(ValueError, match="At least one"):
        compare_variance_reduction({})


def test_variance_reduction_rejects_single_estimate():
    with pytest.raises(ValueError, match="at least two"):
        compare_variance_reduction({"method": [1.0]})


def test_variance_reduction_rejects_multidimensional_estimates():
    with pytest.raises(ValueError, match="1D array"):
        compare_variance_reduction({"method": np.ones((2, 2))})


def test_variance_reduction_rejects_non_finite_estimates():
    with pytest.raises(ValueError, match="finite"):
        compare_variance_reduction({
            "method": [1.0, 2.0, np.nan],
        })


def test_variance_reduction_returns_float_values():
    result = compare_variance_reduction({
        "method": [1.0, 2.0, 3.0],
    })

    assert isinstance(result["method"], float)


# check_repeatability

def test_repeatability_returns_true_for_identical_arrays():
    results = [
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 3.0]),
    ]

    assert check_repeatability(results)


def test_repeatability_returns_false_for_different_arrays():
    results = [
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 4.0]),
    ]

    assert not check_repeatability(results)


def test_repeatability_returns_true_for_identical_scalars():
    assert check_repeatability([5.0, 5.0, 5.0])


def test_repeatability_returns_true_within_tolerance():
    results = [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0 + 1e-10]),
    ]

    assert check_repeatability(results)


def test_repeatability_returns_false_outside_tolerance():
    results = [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.1]),
    ]

    assert not check_repeatability(results, rtol=1e-10, atol=1e-12)


def test_repeatability_returns_false_for_different_shapes():
    results = [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0, 3.0]),
    ]

    assert not check_repeatability(results)


def test_repeatability_accepts_list_inputs():
    results = [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
    ]

    assert check_repeatability(results)


def test_repeatability_rejects_single_result():
    with pytest.raises(ValueError, match="At least two"):
        check_repeatability([np.array([1.0, 2.0])])


def test_repeatability_rejects_negative_relative_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        check_repeatability([1.0, 1.0], rtol=-0.1)


def test_repeatability_rejects_negative_absolute_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        check_repeatability([1.0, 1.0], atol=-0.1)


def test_repeatability_rejects_non_finite_results():
    with pytest.raises(ValueError, match="finite"):
        check_repeatability([
            np.array([1.0, 2.0]),
            np.array([1.0, np.nan]),
        ])


def test_repeatability_returns_boolean():
    result = check_repeatability([[1.0, 2.0], [1.0, 2.0]])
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


def test_gelman_rubin_is_close_to_one_for_well_mixed_chains():
    rng = np.random.default_rng(321)
    chains = rng.normal(size=(4, 10_000))

    assert gelman_rubin(chains) == pytest.approx(1.0, abs=0.03)


def test_gelman_rubin_detects_chains_with_different_means():
    rng = np.random.default_rng(99)

    chains = np.array([
        rng.normal(loc=-5.0, scale=1.0, size=1000),
        rng.normal(loc=5.0, scale=1.0, size=1000),
        rng.normal(loc=0.0, scale=1.0, size=1000),
    ])

    assert gelman_rubin(chains) > 1.05


def test_gelman_rubin_is_invariant_to_location_shift():
    rng = np.random.default_rng(1234)
    chains = rng.normal(size=(4, 500))

    original = gelman_rubin(chains)
    shifted = gelman_rubin(chains + 100.0)

    assert shifted == pytest.approx(original, rel=1e-10, abs=1e-10)


def test_gelman_rubin_is_invariant_to_scale_change():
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

    assert np.isfinite(gelman_rubin(chains))


def test_gelman_rubin_rejects_one_dimensional_input():
    with pytest.raises(ValueError, match="2D array"):
        gelman_rubin([1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    "chains",
    [
        np.ones((1, 10)),
        np.ones((4, 1)),
        np.ones((1, 1)),
    ],
)
def test_gelman_rubin_requires_multiple_chains_and_samples(chains):
    with pytest.raises(ValueError, match="at least 2 chains"):
        gelman_rubin(chains)


def test_gelman_rubin_accepts_minimum_valid_dimensions():
    chains = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
    ])

    assert np.isfinite(gelman_rubin(chains))


def test_gelman_rubin_rejects_non_finite_values():
    chains = np.array([
        [1.0, 2.0, np.nan],
        [2.0, 3.0, 4.0],
    ])

    with pytest.raises(ValueError, match="finite"):
        gelman_rubin(chains)


def test_gelman_rubin_rejects_infinite_values():
    chains = np.array([
        [1.0, 2.0, np.inf],
        [2.0, 3.0, 4.0],
    ])

    with pytest.raises(ValueError, match="finite"):
        gelman_rubin(chains)


# Cross-function consistency

def test_running_mean_matches_numpy_cumulative_mean():
    values = np.array([2.0, -1.0, 4.0, 8.0, 3.0])

    expected = np.array([
        np.mean(values[:index + 1])
        for index in range(len(values))
    ])

    np.testing.assert_allclose(running_mean(values), expected)


def test_running_variance_final_value_matches_numpy():
    values = np.array([2.0, -1.0, 4.0, 8.0, 3.0])

    assert running_variance(values)[-1] == pytest.approx(
        np.var(values, ddof=1)
    )


def test_running_standard_error_final_value_matches_numpy():
    values = np.array([2.0, -1.0, 4.0, 8.0, 3.0])

    expected = np.std(values, ddof=1) / np.sqrt(len(values))

    assert running_standard_error(values)[-1] == pytest.approx(expected)


def test_confidence_interval_is_symmetric_around_running_mean():
    values = np.array([1.0, 3.0, 2.0, 5.0, 4.0])

    lower, upper = confidence_interval_evolution(values)
    means = running_mean(values)

    np.testing.assert_allclose(
        (lower + upper) / 2,
        means,
    )


def test_running_variance_is_never_negative():
    rng = np.random.default_rng(42)
    values = rng.normal(size=1000)

    assert np.all(running_variance(values) >= 0.0)


def test_running_standard_error_is_never_negative():
    rng = np.random.default_rng(42)
    values = rng.normal(size=1000)

    assert np.all(running_standard_error(values) >= 0.0)


def test_running_standard_error_decreases_for_constant_mean_sequence():
    values = np.tile([1.0, -1.0], 500)
    errors = running_standard_error(values)

    assert errors[-1] < errors[10]
