"""Sampling algorithms implemented by this project."""

from collections.abc import Callable
import numpy as np


def _get_rng(rng: np.random.Generator | None) -> np.random.Generator:
    
    """Helper to ensure consistent RNG handling across all functions."""
    return np.random.default_rng() if rng is None else rng


def _get_total_samples(size: int | tuple[int, ...]) -> int:

    """Calculate the total number of elements based on the requested size."""
    if isinstance(size, int):
        if size < 0:
            raise ValueError("size must be non-negative")
        return size
    if any(dim < 0 for dim in size):
        raise ValueError("size dimensions must be non-negative")
    return int(np.prod(size))


def box_muller(
    size: int | tuple[int, ...],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    
    """Generate standard-normal samples using the Box–Muller transform.

    Supports multidimensional sampling by accepting a tuple for `size`.
    """
    rng = _get_rng(rng)
    total_samples = _get_total_samples(size)
    
    if total_samples == 0:
        return np.empty(size, dtype=float)

    # We need pairs of uniform samples for Box-Muller
    pairs = (total_samples + 1) // 2
    u1 = rng.random(pairs)
    u2 = rng.random(pairs)

    # Protect log from zero (consistent with your original implementation)
    u1 = np.maximum(u1, np.finfo(float).tiny)
    
    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * np.pi * u2

    values = np.empty(2 * pairs, dtype=float)
    values[0::2] = radius * np.cos(angle)
    values[1::2] = radius * np.sin(angle)
    
    # Reshape to the requested size and trim if we generated an odd number of samples
    return values[:total_samples].reshape(size)


def normal(
    size: int | tuple[int, ...], 
    rng: np.random.Generator | None = None
) -> np.ndarray:
    
    """Generate standard normal samples using Box-Muller."""
    return box_muller(size, rng=rng)


def uniform(
    low: float = 0.0,
    high: float = 1.0,
    size: int | tuple[int, ...] | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    
    """Generate uniform samples over [low, high)."""

    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Bounds must be finite")
    
    if low >= high:
        raise ValueError("low must be strictly less than high")
    
    rng = _get_rng(rng)
    return rng.uniform(low, high, size=size)


def exponential(
    scale: float = 1.0,
    size: int | tuple[int, ...] | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    
    """Generate exponential samples using the Inverse Transform method."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite strictly positive")
    
    rng = _get_rng(rng)
    # For exponential, F(x) = 1 - exp(-x/scale)
    # Inverse: F^-1(u) = -scale * ln(1 - u)
    # Since (1 - u) is uniform(0,1), we can just use u directly.
    u = rng.uniform(0.0, 1.0, size=size)
    u = np.maximum(u, np.finfo(float).tiny) # Protect log from zero
    return -scale * np.log(u)


def inverse_transform(
    u: np.ndarray,
    inverse_cdf: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:

    u = np.asarray(u, dtype=float)

    if not np.all(np.isfinite(u)):
        raise ValueError("Inputs must be finite")

    if np.any((u < 0.0) | (u > 1.0)):
        raise ValueError("Inverse transform inputs must be in [0, 1]")

    return inverse_cdf(u)