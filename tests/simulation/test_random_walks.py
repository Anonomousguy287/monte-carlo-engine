"""Tests for random-walk and stochastic-process simulations."""

import numpy as np
import pytest

from montecarlo.simulation.random_walks import (
    time_grid,
    discrete_random_walk,
    brownian_motion,
    geometric_brownian_motion,
)


def test_time_grid_has_expected_endpoints_and_spacing():
    grid = time_grid(4, time_horizon=2.0)

    np.testing.assert_allclose(grid, [0.0, 0.5, 1.0, 1.5, 2.0])


def test_time_grid_zero_steps_returns_start_and_endpoint():
    np.testing.assert_allclose(time_grid(0, time_horizon=3.0), [0.0])


@pytest.mark.parametrize("steps", [-1, -5])
def test_time_grid_rejects_negative_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        time_grid(steps)


@pytest.mark.parametrize("horizon", [0, -1, float("nan"), float("inf")])
def test_time_grid_rejects_invalid_time_horizon(horizon):
    with pytest.raises(ValueError, match="time_horizon"):
        time_grid(3, time_horizon=horizon)


def test_discrete_random_walk_has_expected_length_and_starts_at_zero():
    path = discrete_random_walk(20, rng=np.random.default_rng(123))

    assert path.shape == (21,)
    assert path[0] == 0.0


def test_discrete_random_walk_is_reproducible_with_seeded_generators():
    first = discrete_random_walk(30, rng=np.random.default_rng(42))
    second = discrete_random_walk(30, rng=np.random.default_rng(42))

    np.testing.assert_array_equal(first, second)


def test_discrete_random_walk_always_moves_up_when_probability_is_one():
    path = discrete_random_walk(
        5, prob_up=1.0, up_step=2.0, down_step=-1.0,
        rng=np.random.default_rng(1),
    )

    np.testing.assert_allclose(path, [0, 2, 4, 6, 8, 10])


def test_discrete_random_walk_always_moves_down_when_probability_is_zero():
    path = discrete_random_walk(
        4, prob_up=0.0, up_step=2.0, down_step=-3.0,
        rng=np.random.default_rng(1),
    )

    np.testing.assert_allclose(path, [0, -3, -6, -9, -12])


def test_discrete_random_walk_zero_steps_returns_origin():
    np.testing.assert_array_equal(
        discrete_random_walk(0, rng=np.random.default_rng(1)),
        [0.0],
    )


@pytest.mark.parametrize("steps", [-1, -3])
def test_discrete_random_walk_rejects_negative_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        discrete_random_walk(steps)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf")])
def test_discrete_random_walk_rejects_invalid_probability(probability):
    with pytest.raises(ValueError, match="prob_up"):
        discrete_random_walk(5, prob_up=probability)


@pytest.mark.parametrize(
    "up_step,down_step",
    [(float("nan"), -1.0), (1.0, float("inf"))],
)
def test_discrete_random_walk_rejects_non_finite_step_sizes(up_step, down_step):
    with pytest.raises(ValueError, match="up_step and down_step"):
        discrete_random_walk(5, up_step=up_step, down_step=down_step)


def test_brownian_motion_has_expected_length_and_starts_at_zero():
    path = brownian_motion(100, dt=0.1, rng=np.random.default_rng(123))

    assert path.shape == (101,)
    assert path[0] == 0.0


def test_brownian_motion_is_reproducible_with_seeded_generators():
    first = brownian_motion(50, dt=0.2, rng=np.random.default_rng(42))
    second = brownian_motion(50, dt=0.2, rng=np.random.default_rng(42))

    np.testing.assert_array_equal(first, second)


def test_brownian_motion_zero_steps_returns_origin():
    np.testing.assert_array_equal(
        brownian_motion(0, rng=np.random.default_rng(1)),
        [0.0],
    )


@pytest.mark.parametrize("steps", [-1, -2])
def test_brownian_motion_rejects_negative_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        brownian_motion(steps)


@pytest.mark.parametrize("dt", [0, -0.1, float("nan"), float("inf")])
def test_brownian_motion_rejects_invalid_dt(dt):
    with pytest.raises(ValueError, match="dt"):
        brownian_motion(5, dt=dt)


def test_brownian_motion_increment_variance_is_approximately_dt():
    dt = 0.25
    path = brownian_motion(20_000, dt=dt, rng=np.random.default_rng(123))
    increments = np.diff(path)

    assert np.mean(increments) == pytest.approx(0.0, abs=0.01)
    assert np.var(increments) == pytest.approx(dt, rel=0.04)


def test_gbm_has_expected_length_and_starts_at_initial_price():
    path = geometric_brownian_motion(
        s0=100.0, mu=0.05, sigma=0.2, steps=20,
        rng=np.random.default_rng(123),
    )

    assert path.shape == (21,)
    assert path[0] == 100.0


def test_gbm_is_reproducible_with_seeded_generators():
    kwargs = dict(s0=100.0, mu=0.05, sigma=0.2, steps=50, time_horizon=2.0)

    first = geometric_brownian_motion(**kwargs, rng=np.random.default_rng(42))
    second = geometric_brownian_motion(**kwargs, rng=np.random.default_rng(42))

    np.testing.assert_array_equal(first, second)


def test_gbm_with_zero_volatility_follows_deterministic_drift():
    s0 = 100.0
    mu = 0.1
    horizon = 2.0
    steps = 4

    path = geometric_brownian_motion(
        s0=s0, mu=mu, sigma=0.0, steps=steps,
        time_horizon=horizon, rng=np.random.default_rng(1),
    )

    expected_times = np.linspace(0.0, horizon, steps + 1)
    expected = s0 * np.exp(mu * expected_times)

    np.testing.assert_allclose(path, expected)


def test_gbm_zero_steps_returns_initial_price():
    np.testing.assert_array_equal(
        geometric_brownian_motion(
            s0=25.0, mu=0.1, sigma=0.2, steps=0,
            rng=np.random.default_rng(1),
        ),
        [25.0],
    )


@pytest.mark.parametrize("steps", [-1, -4])
def test_gbm_rejects_negative_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        geometric_brownian_motion(100.0, 0.05, 0.2, steps)


@pytest.mark.parametrize("s0", [0, -1, float("nan"), float("inf")])
def test_gbm_rejects_invalid_initial_price(s0):
    with pytest.raises(ValueError, match="s0"):
        geometric_brownian_motion(s0, 0.05, 0.2, 5)


@pytest.mark.parametrize("mu", [float("nan"), float("inf")])
def test_gbm_rejects_non_finite_drift(mu):
    with pytest.raises(ValueError, match="mu"):
        geometric_brownian_motion(100.0, mu, 0.2, 5)


@pytest.mark.parametrize("sigma", [-0.1, float("nan"), float("inf")])
def test_gbm_rejects_invalid_volatility(sigma):
    with pytest.raises(ValueError, match="sigma"):
        geometric_brownian_motion(100.0, 0.05, sigma, 5)


@pytest.mark.parametrize("horizon", [0, -1, float("nan"), float("inf")])
def test_gbm_rejects_invalid_time_horizon(horizon):
    with pytest.raises(ValueError, match="time_horizon"):
        geometric_brownian_motion(
            100.0, 0.05, 0.2, 5, time_horizon=horizon
        )
