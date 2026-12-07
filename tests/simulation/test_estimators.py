import numpy as np
import pytest

from montecarlo.simulation.estimators import (
    estimate_probability,
    integrate,
    estimate_mean,
)


def test_integrate_x_squared_is_close_to_one_third():
    result = integrate(lambda x: x**2, 0.0, 1.0, samples=200_000, seed=7)
    assert abs(result.value - 1.0 / 3.0) < 5 * result.standard_error


def test_probability_standard_normal_tail():
    result = estimate_probability(
        event=lambda x: x > 1.96,
        sampler=lambda n, rng: rng.standard_normal(n),
        samples=300_000,
        seed=7,
    )
    assert abs(result.value - 0.025) < 5 * result.standard_error


def test_integrate_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        integrate(lambda x: x, 1.0, 1.0, samples=100)


def test_estimate_mean_rejects_one_sample():
    with pytest.raises(ValueError):
        estimate_mean(lambda x: x, lambda n, rng: rng.random(n), samples=1)
