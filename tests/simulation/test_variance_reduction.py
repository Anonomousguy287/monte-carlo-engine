"""Tests for variance-reduction tests"""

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


def test_control_variates_with_independent_pilot_sample():
    result = estimate_control_variates(
        function=lambda x: 3.0 * x,
        control=lambda x: x,
        control_mean=0.5,
        sampler=_uniform_sampler,
        samples=500,
        pilot_samples=200,
        seed=42,
    )

    assert result.value == pytest.approx(1.5)
    assert result.samples == 500


def test_control_variates_without_pilot_sample():
    result = estimate_control_variates(
        function=lambda x: 3.0 * x,
        control=lambda x: x,
        control_mean=0.5,
        sampler=_uniform_sampler,
        samples=500,
        seed=42,
    )

    assert result.value == pytest.approx(1.5)
    assert result.samples == 500


def test_control_variates_zero_variance_control():
    result = estimate_control_variates(
        function=lambda x: x,
        control=lambda x: np.ones_like(x),
        control_mean=1.0,
        sampler=_uniform_sampler,
        samples=100,
        seed=42,
    )

    assert np.isfinite(result.value)
    assert np.isfinite(result.standard_error)


def test_control_variates_rejects_non_finite_adjustment():
    calls = 0

    def sampler(n, rng):
        nonlocal calls
        calls += 1

        if calls == 1:
            return np.tile([-1.0, 1.0], n // 2)

        return np.full(n, -1e308)

    def function(x):
        return np.where(np.abs(x) > 1e100, -1e308, -x)

    with pytest.raises(FloatingPointError, match="non-finite"):
        estimate_control_variates(
            function=function,
            control=lambda x: x,
            control_mean=0.0,
            sampler=sampler,
            samples=100,
            pilot_samples=100,
            seed=42,
        )

def test_importance_sampling_known_uniform_expectation():
    result = estimate_importance_sampling(
        function=lambda x: x,
        target_pdf=lambda x: np.where((x >= 0) & (x <= 1), 1.0, 0.0),
        proposal_pdf=lambda x: np.full(x.shape, 0.5),
        sampler=lambda n, rng: rng.uniform(0, 2, size=n),
        samples=20_000,
        seed=42,
    )

    assert result.value == pytest.approx(0.5, abs=0.015)
    assert result.samples == 20_000


def test_importance_sampling_is_reproducible():
    kwargs = dict(
        function=lambda x: x**2,
        target_pdf=lambda x: np.ones_like(x),
        proposal_pdf=lambda x: np.ones_like(x),
        sampler=_uniform_sampler,
        samples=1000,
        seed=42,
    )

    first = estimate_importance_sampling(**kwargs)
    second = estimate_importance_sampling(**kwargs)

    assert first.value == second.value
    assert first.standard_error == second.standard_error


@pytest.mark.parametrize(
    "target_pdf, proposal_pdf",
    [
        (
            lambda x: np.full(x.shape, -1.0),
            lambda x: np.ones_like(x),
        ),
        (
            lambda x: np.ones_like(x),
            lambda x: np.full(x.shape, -1.0),
        ),
    ],
)
def test_importance_sampling_rejects_negative_densities(
    target_pdf,
    proposal_pdf,
):
    with pytest.raises(ValueError, match="non-negative"):
        estimate_importance_sampling(
            function=lambda x: x,
            target_pdf=target_pdf,
            proposal_pdf=proposal_pdf,
            sampler=_uniform_sampler,
            samples=100,
        )


@pytest.mark.parametrize(
    "target_pdf, proposal_pdf",
    [
        (
            lambda x: np.full(x.shape, np.nan),
            lambda x: np.ones_like(x),
        ),
        (
            lambda x: np.ones_like(x),
            lambda x: np.full(x.shape, np.inf),
        ),
    ],
)
def test_importance_sampling_rejects_non_finite_densities(
    target_pdf,
    proposal_pdf,
):
    with pytest.raises(ValueError, match="non-finite"):
        estimate_importance_sampling(
            function=lambda x: x,
            target_pdf=target_pdf,
            proposal_pdf=proposal_pdf,
            sampler=_uniform_sampler,
            samples=100,
        )


def test_importance_sampling_rejects_zero_proposal_with_positive_target():
    with pytest.raises(ValueError, match="Proposal density is zero"):
        estimate_importance_sampling(
            function=lambda x: x,
            target_pdf=lambda x: np.ones_like(x),
            proposal_pdf=lambda x: np.zeros_like(x),
            sampler=_uniform_sampler,
            samples=100,
        )


def test_importance_sampling_handles_both_densities_zero():
    result = estimate_importance_sampling(
        function=lambda x: np.ones_like(x),
        target_pdf=lambda x: np.zeros_like(x),
        proposal_pdf=lambda x: np.zeros_like(x),
        sampler=_uniform_sampler,
        samples=100,
    )

    assert result.value == 0.0
    assert result.standard_error == 0.0


def test_importance_sampling_rejects_overflowing_weights():
    with pytest.raises(FloatingPointError, match="weights"):
        estimate_importance_sampling(
            function=lambda x: np.ones_like(x),
            target_pdf=lambda x: np.full(x.shape, 1e308),
            proposal_pdf=lambda x: np.full(x.shape, 1e-308),
            sampler=_uniform_sampler,
            samples=100,
        )


def test_importance_sampling_rejects_overflowing_weighted_values():
    with pytest.raises(FloatingPointError, match="Weighted observations"):
        estimate_importance_sampling(
            function=lambda x: np.full(x.shape, 1e200),
            target_pdf=lambda x: np.full(x.shape, 1e200),
            proposal_pdf=lambda x: np.ones_like(x),
            sampler=_uniform_sampler,
            samples=100,
        )
