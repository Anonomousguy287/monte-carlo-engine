"""Sampling algorithms implemented by this project."""

import numpy as np


def box_muller(
    samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate standard-normal samples using the Box–Muller transform.

    NumPy supplies the underlying uniform random numbers; the transformation
    from uniforms to normal samples is implemented here.
    """
    if samples < 0:
        raise ValueError("samples must be non-negative")
    if samples == 0:
        return np.empty(0, dtype=float)

    rng = np.random.default_rng() if rng is None else rng
    pairs = (samples + 1) // 2
    u1 = rng.random(pairs)
    u2 = rng.random(pairs)

    # Protect log from zero while keeping values in the valid uniform range.
    u1 = np.maximum(u1, np.finfo(float).tiny)
    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * np.pi * u2

    values = np.empty(2 * pairs, dtype=float)
    values[0::2] = radius * np.cos(angle)
    values[1::2] = radius * np.sin(angle)
    return values[:samples]
