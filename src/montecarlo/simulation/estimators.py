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


def _interval(
    value: float, standard_error: float, confidence: float
) -> tuple[float, float]:
    
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)  # 1.96 for 95%
    return (value - z * standard_error, value + z * standard_error)


def _wilson_interval(
    successes: float, samples: int, confidence: float
) -> tuple[float, float]:
    
    """Wilson score interval for a binomial proportion (better for p near 0 or 1)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if samples == 0:
        return (0.0, 1.0)
    
    p = successes / samples
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    denominator = 1 + z**2 / samples
    centre = (p + z**2 / (2 * samples)) / denominator
    margin = (z / denominator) * np.sqrt(p * (1 - p) / samples + z**2 / (4 * samples**2))
    
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _check_observations(values: np.ndarray, samples: int, name: str) -> np.ndarray:

    values = np.asarray(values, dtype=float)
    if values.shape != (samples,):
        raise ValueError(f"{name} must return one value per sample")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} returned non-finite values (NaN or Inf)")
    return values


def _summarise(values: np.ndarray, confidence: float = 0.95) -> Estimate:

    """Mean of i.i.d. observations, with standard error s / sqrt(N)."""
    values = np.asarray(values, dtype=float)
    
    if values.ndim != 1 or values.size < 2:
        raise ValueError("At least two one-dimensional observations are required.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Observations must be finite.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
        
    value = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(values.size))
    return Estimate(value, se, _interval(value, se, confidence), int(values.size))


def estimate_mean(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    
    """Estimate E[function(X)] where X is drawn by `sampler`."""
    if samples < 2:
        raise ValueError("samples must be at least 2")
    rng = np.random.default_rng(seed)
    observations = _check_observations(
        function(sampler(samples, rng)), samples, "function"
    )
    return _summarise(observations, confidence)


def estimate_variance(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    
    """Estimate Var(function(X)); standard error sqrt((m4 - s^4) / N).
    
    Note: This asymptotic standard error assumes that the fourth central 
    moment (m4) of the underlying distribution is finite.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")
    rng = np.random.default_rng(seed)
    x = _check_observations(function(sampler(samples, rng)), samples, "function")
    var = float(x.var(ddof=1))
    
    # m4 is the 4th central moment. 
    m4 = float(np.mean((x - x.mean()) ** 4))
    se = float(np.sqrt(max(m4 - var**2, 0.0) / samples))
    return Estimate(var, se, _interval(var, se, confidence), samples)


def estimate_probability(
    event: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    
    """P(event(X)) = E[indicator of the event]."""
    if samples < 2:
        raise ValueError("samples must be at least 2")
    rng = np.random.default_rng(seed)
    
    raw_event = event(sampler(samples, rng))
    
    # Validate that the event returns strictly boolean-like values
    event_values = np.asarray(raw_event)
    if not np.all(np.isin(event_values, [0, 1, True, False])):
        raise ValueError("event must return boolean or 0/1 values")
        
    observations = _check_observations(event_values, samples, "event")
    value = float(observations.mean())
    
    # Calculate success count directly from the validated array
    successes = float(np.sum(observations))
    se = float(np.sqrt(value * (1 - value) / samples))
    
    # Use Wilson interval instead of standard normal approximation
    return Estimate(value, se, _wilson_interval(successes, samples, confidence), samples)


def integrate(
    function: Callable[[np.ndarray], np.ndarray],
    lower: float,
    upper: float,
    samples: int = 100_000,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    
    """Integral over [lower, upper] = (upper - lower) * E[function(U)], U uniform."""
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("Require finite bounds with upper > lower")
    return estimate_mean(
        lambda x: (upper - lower) * np.asarray(function(x), dtype=float),
        lambda n, rng: rng.uniform(lower, upper, size=n),
        samples,
        seed,
        confidence,
    )


def integrate_box(
    function: Callable[[np.ndarray], np.ndarray],
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
    samples: int = 100_000,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    
    """N-dimensional integral over a box defined by `lower` and `upper` arrays."""
    if not isinstance(samples, int) or samples < 2:
        raise ValueError("samples must be an integer >= 2")
        
    lower = np.atleast_1d(np.asarray(lower, dtype=float))
    upper = np.atleast_1d(np.asarray(upper, dtype=float))
    
    if lower.ndim != 1 or upper.ndim != 1:
        raise ValueError("lower and upper must be one-dimensional")
    if lower.size == 0:
        raise ValueError("bounds cannot be empty")
    if lower.shape != upper.shape:
        raise ValueError("lower and upper must have the same shape")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("Require finite bounds")
    if np.any(upper <= lower):
        raise ValueError("All upper bounds must be strictly greater than lower bounds")
        
    volume = float(np.prod(upper - lower))
    if not np.isfinite(volume):
        raise ValueError("Volume is too large; numerical overflow occurred in high dimensions.")
    
    def uniform_sampler(n: int, rng: np.random.Generator) -> np.ndarray:
        # Generates an (n, dim) array of multidimensional uniform samples
        return rng.uniform(lower, upper, size=(n, len(lower)))
        
    return estimate_mean(
        lambda x: volume * np.asarray(function(x), dtype=float),
        uniform_sampler,
        samples,
        seed,
        confidence,
    )


class SequentialMean:
    """Sequential accumulator for the mean and variance using Welford's algorithm.
    
    Note: This is a sequential *accumulator*, not an automatic sequential 
    *stopping* estimator. It does not decide when enough samples have been collected; 
    the user must check `samples` or the standard error externally.
    
    Note on Intervals: We use a normal approximation interval. A Student-t 
    interval would be more accurate for small sample sizes, but implementing 
    the inverse t-distribution without SciPy is unnecessarily complex for this module.
    """
    
    def __init__(self, confidence: float = 0.95):
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        self.confidence = confidence
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0  # Sum of squared differences from the mean
        
    def update(self, values: np.ndarray | float) -> None:
        """Update the estimator with a batch of new observations."""
        values = np.atleast_1d(values)
        
        if values.size == 0:
            raise ValueError("Cannot update with an empty batch.")
        if values.ndim != 1:
            raise ValueError("Observations must be one-dimensional.")
        if not np.issubdtype(values.dtype, np.number):
            raise ValueError("Observations must be numeric.")
        if not np.all(np.isfinite(values)):
            raise ValueError("Observations must be finite.")
            
        n_b = len(values)
        mean_b = np.mean(values)
        M2_b = np.sum((values - mean_b) ** 2)
        
        delta = mean_b - self.mean
        total_n = self.n + n_b
        
        self.mean += delta * n_b / total_n
        self.M2 += M2_b + delta**2 * self.n * n_b / total_n
        self.n = total_n
        
    @property
    def variance(self) -> float:
        """Return the current sample variance (with Bessel's correction)."""
        if self.n < 2:
            raise ValueError("At least two observations are required for variance")
        return float(self.M2 / (self.n - 1))
        
    @property
    def standard_error(self) -> float:
        """Return the current standard error of the mean."""
        if self.n < 2:
            raise ValueError("At least two observations are required for standard error")
        return float(np.sqrt(self.variance / self.n))
        
    def result(self) -> Estimate:
        """Return the current estimate and uncertainty."""
        if self.n < 2:
            raise ValueError("At least two observations are required for an estimate")
        value = self.mean
        se = self.standard_error
        return Estimate(value, se, _interval(value, se, self.confidence), self.n)