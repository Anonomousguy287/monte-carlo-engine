"""Random walk and stochastic process simulations."""

import numpy as np


def _get_rng(rng: np.random.Generator | None) -> np.random.Generator:

    return np.random.default_rng() if rng is None else rng


def time_grid(
    steps: int,
    time_horizon: float = 1.0,
) -> np.ndarray:

    """Generate a uniformly spaced time grid for a simulation path.
    
    Returns an array of length `steps + 1`, starting at 0.0 and ending at 
    `time_horizon`.
    """
    if not np.isfinite(time_horizon) or time_horizon <= 0:
        raise ValueError("time_horizon must be finite and strictly positive")
    if steps < 0:
        raise ValueError("steps must be non-negative")

    return np.linspace(0.0, time_horizon, steps + 1)


def discrete_random_walk(
    steps: int,
    prob_up: float = 0.5,
    up_step: float = 1.0,
    down_step: float = -1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:

    """Generate a 1D discrete random walk.
    
    At each step, the walk goes up by `up_step` with probability `prob_up`, 
    and down by `down_step` otherwise.
    
    Returns an array of length `steps + 1`, starting at 0.0.
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if not np.isfinite(prob_up) or not (0 <= prob_up <= 1):
        raise ValueError("prob_up must be finite and between 0 and 1")
    if not np.isfinite(up_step) or not np.isfinite(down_step):
        raise ValueError("up_step and down_step must be finite")

    rng = _get_rng(rng)
    
    if steps == 0:
        return np.array([0.0])

    # Generate boolean mask of up/down moves
    moves_up = rng.random(steps) < prob_up
    
    # Assign step sizes
    steps_array = np.where(moves_up, up_step, down_step)
    
    # Cumulative sum gives the path
    path = np.insert(np.cumsum(steps_array), 0, 0.0)
    
    return path


def brownian_motion(
    steps: int,
    dt: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:

    """Generate a standard Brownian motion (Wiener process) path.
    
    W_{t+dt} = W_t + sqrt(dt) * Z_t, where Z_t ~ N(0, 1).
    
    Returns an array of length `steps + 1`, starting at 0.0.
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and strictly positive")

    rng = _get_rng(rng)
    
    if steps == 0:
        return np.array([0.0])
    
    # Standard normal increments
    z = rng.normal(0.0, 1.0, steps)
    
    # Scale by sqrt(dt)
    increments = np.sqrt(dt) * z
    
    # Cumulative sum to get the path
    path = np.insert(np.cumsum(increments), 0, 0.0)
    
    return path


def geometric_brownian_motion(
    s0: float,
    mu: float,
    sigma: float,
    steps: int,
    time_horizon: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:

    """Generate a Geometric Brownian Motion (GBM) path.
    
    Commonly used for stock prices. 
    S_{t+dt} = S_t * exp((mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z_t)
    
    Returns an array of length `steps + 1`, starting at `s0`.
    Note: Extremely large parameters or long time horizons may cause the 
    exponential to overflow to infinity, which is mathematically expected 
    for explosive GBM paths.
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if not np.isfinite(s0) or s0 <= 0:
        raise ValueError("s0 must be finite and strictly positive")
    if not np.isfinite(mu):
        raise ValueError("mu must be finite")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative")
    if not np.isfinite(time_horizon) or time_horizon <= 0:
        raise ValueError("time_horizon must be finite and strictly positive")

    rng = _get_rng(rng)
    
    if steps == 0:
        return np.array([s0])

    dt = time_horizon / steps
    
    # Precompute constants
    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)
    
    # Standard normal increments
    z = rng.normal(0.0, 1.0, steps)
    
    # Calculate log returns
    log_returns = drift + diffusion * z
    
    # Convert to price path (using errstate to silence overflow warnings if it blows up)
    with np.errstate(over="ignore"):
        path = s0 * np.exp(np.insert(np.cumsum(log_returns), 0, 0.0))
    
    return path