"""Tests for random-walk and stochastic-process simulations."""

import numpy as np
import pytest

from montecarlo.simulation.random_walks import (
    time_grid,
    discrete_random_walk,
    brownian_motion,
    geometric_brownian_motion,
    particle_transport,
    euler_maruyama,
    diffusion_process,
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
    with pytest.raises(ValueError, match="must be finite"):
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

def test_discrete_random_walk_supports_initial_position():
    path = discrete_random_walk(
        5,
        initial_position=10.0,
        rng=np.random.default_rng(1),
    )
    assert path[0] == 10.0


def test_random_walks_reject_non_integer_steps():
    for function, args in [
        (time_grid, (2.5,)),
        (discrete_random_walk, (2.5,)),
        (brownian_motion, (2.5,)),
        (geometric_brownian_motion, (100.0, 0.05, 0.2, 2.5)),
    ]:
        with pytest.raises((TypeError, ValueError)):
            function(*args)


def test_random_walk_rejects_invalid_rng():
    with pytest.raises(TypeError, match="rng"):
        discrete_random_walk(5, rng="invalid")


def test_euler_maruyama_deterministic_drift():
    path = euler_maruyama(
        drift=lambda x, t: 2.0,
        diffusion=lambda x, t: 0.0,
        initial_value=1.0,
        steps=10,
        time_horizon=1.0,
        rng=np.random.default_rng(42),
    )
    np.testing.assert_allclose(path, np.linspace(1.0, 3.0, 11))


def test_euler_maruyama_zero_drift_and_diffusion():
    path = euler_maruyama(
        drift=lambda x, t: 0.0,
        diffusion=lambda x, t: 0.0,
        initial_value=5.0,
        steps=10,
        rng=np.random.default_rng(42),
    )
    np.testing.assert_array_equal(path, np.full(11, 5.0))


def test_diffusion_process_matches_euler_maruyama():
    first = diffusion_process(
        1.0, lambda x, t: 0.1, lambda x, t: 0.2,
        20, rng=np.random.default_rng(42),
    )
    second = euler_maruyama(
        lambda x, t: 0.1, lambda x, t: 0.2,
        1.0, 20, rng=np.random.default_rng(42),
    )
    np.testing.assert_array_equal(first, second)


def test_particle_transport_shape_and_initial_positions():
    initial = np.array([0.0, 1.0, 2.0])
    paths = particle_transport(
        initial,
        drift=0.5,
        diffusion=0.1,
        steps=20,
        rng=np.random.default_rng(42),
    )
    assert paths.shape == (21, 3)
    np.testing.assert_array_equal(paths[0], initial)


def test_particle_transport_zero_diffusion_is_deterministic():
    paths = particle_transport(
        np.array([0.0, 1.0]),
        drift=2.0,
        diffusion=0.0,
        steps=4,
        time_horizon=2.0,
        rng=np.random.default_rng(42),
    )
    expected = np.array([
        [0.0, 1.0],
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
        [4.0, 5.0],
    ])
    np.testing.assert_allclose(paths, expected)
