"""Basic Monte Carlo estimators (initial Python reference implementation)."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Estimate:
    """Point estimate and basic uncertainty statistics."""

    value: float
    standard_error: float
    confidence_interval: tuple[float, float]
    samples: int


def _summarise(values: np.ndarray) -> Estimate:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("At least two one-dimensional observations are required.")

    value = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / np.sqrt(values.size))
    margin = 1.96 * standard_error
    return Estimate(
        value=value,
        standard_error=standard_error,
        confidence_interval=(value - margin, value + margin),
        samples=int(values.size),
    )


def estimate_probability(
    event: Callable[[np.ndarray], np.ndarray],
    sampler: Callable[[int, np.random.Generator], np.ndarray],
    samples: int,
    seed: int | None = None,
) -> Estimate:
    """Estimate P(event(X)) using samples returned by `sampler`."""
    if samples < 2:
        raise ValueError("samples must be at least 2")

    rng = np.random.default_rng(seed)
    observations = np.asarray(event(sampler(samples, rng)), dtype=float)
    if observations.shape != (samples,):
        raise ValueError("event must return one boolean/numeric value per sample")
    return _summarise(observations)


def integrate(
    function: Callable[[np.ndarray], np.ndarray],
    lower: float,
    upper: float,
    samples: int = 100_000,
    seed: int | None = None,
) -> Estimate:
    """Estimate the one-dimensional integral of `function` over [lower, upper]."""
    if samples < 2:
        raise ValueError("samples must be at least 2")
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("Require finite bounds with upper > lower")

    rng = np.random.default_rng(seed)
    x = rng.uniform(lower, upper, size=samples)
    observations = (upper - lower) * np.asarray(function(x), dtype=float)
    if observations.shape != (samples,):
        raise ValueError("function must return one value per input sample")
    return _summarise(observations)
