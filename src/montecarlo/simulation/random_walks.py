from collections.abc import Callable

import numpy as np

from .. import _backend
from .core import _validate_integer


def _get_rng(rng: np.random.Generator | None) -> np.random.Generator:
    """Return a random generator, validating supplied generators."""
    if rng is None:
        return np.random.default_rng()

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator or None")

    return rng


def _validate_finite(value: float, name: str) -> float:
    """Validate a finite real scalar."""
    if not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a finite real scalar")

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")

    return value


def time_grid(
    steps: int,
    time_horizon: float = 1.0,
) -> np.ndarray:
    """Create a uniformly spaced time grid from zero to a final time.

The returned grid contains ``steps + 1`` points, including both endpoints.
When ``steps`` is zero, the grid contains only the initial time.

Args:
    steps: Number of time intervals. Must be a non-negative integer.
    time_horizon: Final time, measured from zero. Must be finite and
        strictly positive.

Returns:
    numpy.ndarray: One-dimensional array of ``steps + 1`` equally spaced
    time points.

Raises:
    ValueError: If ``steps`` is negative or ``time_horizon`` is not
        strictly positive or finite.
    TypeError: If ``steps`` is not an integer or is a boolean."""
    _validate_integer(steps, "steps", minimum=0)
    time_horizon = _validate_finite(time_horizon, "time_horizon")

    if time_horizon <= 0:
        raise ValueError("time_horizon must be strictly positive")

    return np.linspace(0.0, time_horizon, steps + 1)


def discrete_random_walk(
    steps: int,
    prob_up: float = 0.5,
    up_step: float = 1.0,
    down_step: float = -1.0,
    rng: np.random.Generator | None = None,
    initial_position: float = 0.0,
    backend: str = "auto",
) -> np.ndarray:
    """Simulate a one-dimensional discrete random walk.

At each step, the position changes by ``up_step`` with probability
``prob_up`` and by ``down_step`` otherwise. The initial position is
included as the first element of the returned path.

The native backend is available only for symmetric steps where
``up_step`` is positive and ``down_step == -up_step``. Other step
configurations use the Python implementation. Backend selection is
controlled by ``backend``.

Args:
    steps: Number of random-walk steps. Must be a non-negative integer.
    prob_up: Probability of taking an upward step, in the interval [0, 1].
    up_step: Position increment for an upward move.
    down_step: Position increment for a downward move.
    rng: Optional NumPy random-number generator. If omitted, a new
        generator is created.
    initial_position: Starting position of the walk.
    backend: Backend selection: ``"auto"``, ``"python"`` or ``"cpp"``.

Returns:
    numpy.ndarray: One-dimensional path containing the initial position
    followed by one position per step; its length is ``steps + 1``.

Raises:
    ValueError: If ``steps`` is negative, ``prob_up`` is outside [0, 1],
        or a numeric parameter is non-finite.
    TypeError: If ``steps`` is not an integer or ``rng`` is not a
        ``numpy.random.Generator``.
    ValueError: If the requested backend is invalid or unavailable.
    FloatingPointError: If the computed path contains non-finite values.

Notes:
    Python and C++ backends use different random-number streams and are
    not expected to produce identical paths for the same seed."""
    _backend.validate_backend(backend)
    _validate_integer(steps, "steps", minimum=0)

    prob_up = _validate_finite(prob_up, "prob_up")
    up_step = _validate_finite(up_step, "up_step")
    down_step = _validate_finite(down_step, "down_step")
    initial_position = _validate_finite(
        initial_position, "initial_position"
    )

    if not 0.0 <= prob_up <= 1.0:
        raise ValueError("prob_up must be between 0 and 1")

    rng = _get_rng(rng)

    def python_path():
        if steps == 0:
            return np.array([initial_position])
        moves_up = rng.random(steps) < prob_up
        increments = np.where(moves_up, up_step, down_step)
        with np.errstate(over="ignore", invalid="ignore"):
            path = initial_position + np.insert(np.cumsum(increments), 0, 0.0)
        if not np.all(np.isfinite(path)):
            raise FloatingPointError("Random walk produced non-finite values")
        return path

    # The native options describe a symmetric +/- step, so asymmetric steps
    # deliberately stay on the Python implementation.
    cpp_adapter = None
    if steps > 0 and up_step > 0 and down_step == -up_step:
        def cpp_adapter():
            options = _backend._cpp_core.RandomWalkOptions()
            options.initial_position = initial_position
            options.step_size = up_step
            options.probability_up = prob_up
            seed = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
            return np.asarray(
                _backend.cpp_function("simulate_random_walk_1d")(steps, seed, options),
                dtype=float,
            )

    return _backend.dispatch(
        "simulate_random_walk_1d",
        backend=backend,
        python_call=python_path,
        cpp_call=cpp_adapter,
    )


def brownian_motion(
    steps: int,
    dt: float = 1.0,
    rng: np.random.Generator | None = None,
    initial_position: float = 0.0,
    backend: str = "auto",
) -> np.ndarray:
    """Simulate a standard one-dimensional Brownian motion path.

Each increment is independently sampled from a normal distribution with
mean zero and variance ``dt``. The initial position is included in the
path. The simulated time horizon is ``steps * dt``.

Args:
    steps: Number of time increments. Must be a non-negative integer.
    dt: Positive time increment between consecutive observations.
    rng: Optional NumPy random-number generator. If omitted, a new
        generator is created.
    initial_position: Starting value of the Brownian path.
    backend: Backend selection: ``"auto"``, ``"python"`` or ``"cpp"``.

Returns:
    numpy.ndarray: One-dimensional path of length ``steps + 1``,
    beginning at ``initial_position``.

Raises:
    ValueError: If ``steps`` is negative, ``dt`` is not strictly positive,
        or a numeric parameter is non-finite.
    TypeError: If ``steps`` is not an integer or ``rng`` is not a
        ``numpy.random.Generator``.
    ValueError: If the requested backend is invalid or unavailable.
    FloatingPointError: If the computed path contains non-finite values.

Notes:
    When ``steps`` is zero, the result contains only the initial position.
    Python and C++ backends are not expected to generate identical paths
    from the same seed."""
    _backend.validate_backend(backend)
    _validate_integer(steps, "steps", minimum=0)
    dt = _validate_finite(dt, "dt")
    initial_position = _validate_finite(
        initial_position, "initial_position"
    )

    if dt <= 0:
        raise ValueError("dt must be strictly positive")

    rng = _get_rng(rng)

    def python_path():
        if steps == 0:
            return np.array([initial_position])
        increments = np.sqrt(dt) * rng.normal(size=steps)
        with np.errstate(over="ignore", invalid="ignore"):
            path = initial_position + np.insert(np.cumsum(increments), 0, 0.0)
        if not np.all(np.isfinite(path)):
            raise FloatingPointError("Brownian motion produced non-finite values")
        return path

    def cpp_adapter():
        options = _backend._cpp_core.BrownianOptions()
        options.initial_value = initial_position
        options.duration = steps * dt
        options.volatility = 1.0
        seed = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
        result = _backend.cpp_function("simulate_brownian_motion")(steps, seed, options)
        return np.asarray(result.values, dtype=float)

    return _backend.dispatch(
        "simulate_brownian_motion",
        backend=backend,
        python_call=python_path,
        cpp_call=cpp_adapter if steps > 0 else None,
    )


def geometric_brownian_motion(
    s0: float,
    mu: float,
    sigma: float,
    steps: int,
    time_horizon: float = 1.0,
    rng: np.random.Generator | None = None,
    backend: str = "auto",
) -> np.ndarray:
    """Simulate a one-dimensional geometric Brownian motion path.

The process uses the log-Euler discretisation of

``dS = mu * S * dt + sigma * S * dW``.

The initial value is included in the returned path. The time interval
[0, ``time_horizon``] is divided into ``steps`` equal increments.

Args:
    s0: Initial process value. Must be strictly positive.
    mu: Constant drift parameter.
    sigma: Volatility parameter. Must be non-negative.
    steps: Number of time increments. Must be a non-negative integer.
    time_horizon: Positive total simulation time.
    rng: Optional NumPy random-number generator. If omitted, a new
        generator is created.
    backend: Backend selection: ``"auto"``, ``"python"`` or ``"cpp"``.

Returns:
    numpy.ndarray: One-dimensional path of length ``steps + 1``,
    beginning at ``s0``.

Raises:
    ValueError: If ``s0`` or ``time_horizon`` is not strictly positive,
        ``sigma`` is negative, ``steps`` is negative, or a numeric
        parameter is non-finite.
    TypeError: If ``steps`` is not an integer or ``rng`` is not a
        ``numpy.random.Generator``.
    ValueError: If the requested backend is invalid or unavailable.
    FloatingPointError: If the computed path contains non-finite values.

Notes:
    When ``steps`` is zero, the result contains only ``s0``. Python and
    C++ backends may produce different paths because their random-number
    streams are different."""
    _backend.validate_backend(backend)
    _validate_integer(steps, "steps", minimum=0)

    s0 = _validate_finite(s0, "s0")
    mu = _validate_finite(mu, "mu")
    sigma = _validate_finite(sigma, "sigma")
    time_horizon = _validate_finite(time_horizon, "time_horizon")

    if s0 <= 0:
        raise ValueError("s0 must be strictly positive")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if time_horizon <= 0:
        raise ValueError("time_horizon must be strictly positive")

    rng = _get_rng(rng)

    def python_path():
        if steps == 0:
            return np.array([s0])
        dt = time_horizon / steps
        drift = (mu - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt)
        increments = drift + diffusion * rng.normal(size=steps)
        with np.errstate(over="ignore", invalid="ignore"):
            log_path = np.insert(np.cumsum(increments), 0, 0.0)
            path = s0 * np.exp(log_path)
        if not np.all(np.isfinite(path)):
            raise FloatingPointError(
                "Geometric Brownian motion produced non-finite values"
            )
        return path

    def cpp_adapter():
        options = _backend._cpp_core.GeometricBrownianOptions()
        options.initial_value = s0
        options.drift = mu
        options.volatility = sigma
        options.duration = time_horizon
        seed = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
        result = _backend.cpp_function("simulate_geometric_brownian_motion")(
            steps, seed, options
        )
        return np.asarray(result.values, dtype=float)

    return _backend.dispatch(
        "simulate_geometric_brownian_motion",
        backend=backend,
        python_call=python_path,
        cpp_call=cpp_adapter if steps > 0 else None,
    )


def euler_maruyama(
    drift: Callable,
    diffusion: Callable,
    initial_value: float,
    steps: int,
    time_horizon: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Numerically integrate a one-dimensional stochastic differential equation.

The simulated process follows the Itô SDE

``dX = drift(X, t) dt + diffusion(X, t) dW``.

The Euler-Maruyama update uses one normally distributed Brownian
increment per time step. Both callbacks receive the current state and
time as ``(x, t)`` and must return finite real scalar values.

Args:
    drift: Callable returning the drift coefficient at the current
        state and time.
    diffusion: Callable returning the diffusion coefficient at the
        current state and time.
    initial_value: Process value at time zero.
    steps: Number of time increments. Must be a non-negative integer.
    time_horizon: Positive total integration time.
    rng: Optional NumPy random-number generator. If omitted, a new
        generator is created.

Returns:
    numpy.ndarray: One-dimensional path of length ``steps + 1``,
    including the initial value and each subsequent Euler-Maruyama state.

Raises:
    TypeError: If either callback is not callable, ``steps`` is not an
        integer, or ``rng`` is not a NumPy generator.
    ValueError: If ``steps`` is negative, the time horizon is not
        strictly positive, or a scalar parameter or callback result is
        not a finite real scalar.
    FloatingPointError: If an integration step produces a non-finite
        state.

Notes:
    This is a time-discretised approximation to the SDE, not an exact
    continuous-time solution. Its accuracy depends on the step size and
    regularity of the drift and diffusion functions."""
    _validate_integer(steps, "steps", minimum=0)

    initial_value = _validate_finite(initial_value, "initial_value")
    time_horizon = _validate_finite(time_horizon, "time_horizon")

    if time_horizon <= 0:
        raise ValueError("time_horizon must be strictly positive")
    if not callable(drift) or not callable(diffusion):
        raise TypeError("drift and diffusion must be callable")

    rng = _get_rng(rng)
    times = time_grid(steps, time_horizon)

    path = np.empty(steps + 1)
    path[0] = initial_value

    if steps == 0:
        return path

    dt = time_horizon / steps
    sqrt_dt = np.sqrt(dt)
    increments = rng.normal(size=steps)

    for i in range(steps):
        t = times[i]
        x = path[i]

        drift_value = _validate_finite(
            drift(x, t), "drift output"
        )
        diffusion_value = _validate_finite(
            diffusion(x, t), "diffusion output"
        )

        with np.errstate(over="ignore", invalid="ignore"):
            next_value = (
                x
                + drift_value * dt
                + diffusion_value * sqrt_dt * increments[i]
            )

        if not np.isfinite(next_value):
            raise FloatingPointError(
                "Euler-Maruyama produced a non-finite value"
            )

        path[i + 1] = next_value

    return path


def diffusion_process(
    initial_value: float,
    drift: Callable,
    diffusion: Callable,
    steps: int,
    time_horizon: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate a one-dimensional diffusion process using Euler-Maruyama.

This is a convenience wrapper around :func:`euler_maruyama` and uses
the same discretisation, callback conventions and validation.

Args:
    initial_value: Process value at time zero.
    drift: Callable returning the drift coefficient as a function of
        the current state and time, with signature ``(x, t)``.
    diffusion: Callable returning the diffusion coefficient as a
        function of the current state and time, with signature ``(x, t)``.
    steps: Number of time increments. Must be a non-negative integer.
    time_horizon: Positive total simulation time.
    rng: Optional NumPy random-number generator. If omitted, a new
        generator is created.

Returns:
    numpy.ndarray: One-dimensional simulated path of length
    ``steps + 1``, including the initial value.

Raises:
    TypeError: If either callback is not callable, ``steps`` is not an
        integer, or ``rng`` is not a NumPy generator.
    ValueError: If the initial value or time horizon is invalid, or a
        callback returns a non-finite or non-real scalar.
    FloatingPointError: If an integration step produces a non-finite
        state."""
    return euler_maruyama(
        drift=drift,
        diffusion=diffusion,
        initial_value=initial_value,
        steps=steps,
        time_horizon=time_horizon,
        rng=rng,
    )


def particle_transport(
    initial_positions: np.ndarray,
    drift: float,
    diffusion: float,
    steps: int,
    time_horizon: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate one-dimensional transport of multiple stochastic particles.

Each particle experiences a constant drift and independent Brownian
increments with the supplied diffusion coefficient. The same time grid
is used for every particle.

Args:
    initial_positions: Non-empty one-dimensional array of finite,
        real-valued starting positions.
    drift: Constant drift coefficient.
    diffusion: Non-negative coefficient multiplying the Brownian
        increments.
    steps: Number of time increments. Must be a non-negative integer.
    time_horizon: Positive total simulation time.
    rng: Optional NumPy random-number generator. If omitted, a new
        generator is created.

Returns:
    numpy.ndarray: Array with shape ``(steps + 1, n_particles)``.
    Row zero contains the initial positions; each subsequent row
    contains the particle positions after one time step.

Raises:
    TypeError: If ``steps`` is not an integer, ``rng`` is not a NumPy
        generator, or the initial positions cannot be converted to
        numeric values.
    ValueError: If the initial positions are not a non-empty
        one-dimensional finite real array, ``steps`` is negative,
        ``diffusion`` is negative, or the time horizon or another scalar
        parameter is invalid.
    FloatingPointError: If the simulated positions contain non-finite
        values.

Notes:
    Particle increments are generated independently across particles
    and time steps. When ``steps`` is zero, the result contains one row
    holding the initial positions."""
    _validate_integer(steps, "steps", minimum=0)

    drift = _validate_finite(drift, "drift")
    diffusion = _validate_finite(diffusion, "diffusion")
    time_horizon = _validate_finite(time_horizon, "time_horizon")

    if diffusion < 0:
        raise ValueError("diffusion must be non-negative")
    if time_horizon <= 0:
        raise ValueError("time_horizon must be strictly positive")

    positions = np.asarray(initial_positions)

    if np.iscomplexobj(positions):
        raise ValueError("initial_positions must be real-valued")

    try:
        positions = np.asarray(positions, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("initial_positions must be numeric") from exc

    if positions.ndim != 1 or positions.size == 0:
        raise ValueError("initial_positions must be a non-empty 1D array")
    if not np.all(np.isfinite(positions)):
        raise ValueError("initial_positions must contain finite values")

    rng = _get_rng(rng)

    result = np.empty((steps + 1, positions.size))
    result[0] = positions

    if steps == 0:
        return result

    dt = time_horizon / steps
    increments = (
        drift * dt
        + diffusion * np.sqrt(dt) * rng.normal(size=(steps, positions.size))
    )

    with np.errstate(over="ignore", invalid="ignore"):
        result[1:] = positions + np.cumsum(increments, axis=0)

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Particle transport produced non-finite positions"
        )

    return result
