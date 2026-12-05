"""Basic Monte Carlo estimators."""

from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable

import numpy as np

Sampler = Callable[[int, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class Estimate:
    """Point estimate and basic uncertainty statistics."""

    value: float
    standard_error: float
    confidence_interval: tuple[float, float]
    samples: int


def _interval(value: float, standard_error: float, confidence: float) -> tuple[float, float]:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)  # 1.96 for 95%
    return (value - z * standard_error, value + z * standard_error)


def _check_observations(values: np.ndarray, samples: int, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape != (samples,):
        raise ValueError(f"{name} must return one value per sample")
    return values


def _summarise(values: np.ndarray, confidence: float = 0.95) -> Estimate:
    """Mean of i.i.d. observations, with standard error s / sqrt(N)."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("At least two one-dimensional observations are required.")
    value = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(values.size))
    return Estimate(value, se, _interval(value, se, confidence), int(values.size))


def estimate_mean(function, sampler: Sampler, samples: int, seed: int | None = None,
                  confidence: float = 0.95) -> Estimate:
    """Estimate E[function(X)] where X is drawn by `sampler`."""
    if samples < 2:
        raise ValueError("samples must be at least 2")
    rng = np.random.default_rng(seed)
    observations = _check_observations(function(sampler(samples, rng)), samples, "function")
    return _summarise(observations, confidence)


def estimate_variance(function, sampler: Sampler, samples: int, seed: int | None = None,
                      confidence: float = 0.95) -> Estimate:
    """Estimate Var(function(X)); standard error sqrt((m4 - s^4) / N)."""
    if samples < 2:
        raise ValueError("samples must be at least 2")
    rng = np.random.default_rng(seed)
    x = _check_observations(function(sampler(samples, rng)), samples, "function")
    var = float(x.var(ddof=1))
    m4 = float(np.mean((x - x.mean()) ** 4))
    se = float(np.sqrt(max(m4 - var**2, 0.0) / samples))
    return Estimate(var, se, _interval(var, se, confidence), samples)


def estimate_probability(event, sampler: Sampler, samples: int, seed: int | None = None,
                         confidence: float = 0.95) -> Estimate:
    """P(event(X)) = E[indicator of the event]."""
    return estimate_mean(lambda x: np.asarray(event(x), dtype=float),
                         sampler, samples, seed, confidence)


def integrate(function, lower: float, upper: float, samples: int = 100_000,
              seed: int | None = None, confidence: float = 0.95) -> Estimate:
    """Integral over [lower, upper] = (upper - lower) * E[function(U)], U uniform."""
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("Require finite bounds with upper > lower")
    return estimate_mean(
        lambda x: (upper - lower) * np.asarray(function(x), dtype=float),
        lambda n, rng: rng.uniform(lower, upper, size=n),
        samples, seed, confidence,
    )