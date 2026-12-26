"""Monte Carlo estimators and online summary statistics.

Provides expectation, variance and event-probability estimation, Monte Carlo
integration over one- and multi-dimensional boxes, and an online mean
accumulator. Estimator functions use caller-supplied vectorised functions and
samplers and return an :class:`Estimate` containing uncertainty information.
"""

from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable

import numpy as np

from .. import _backend


Sampler = Callable[[int, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class Estimate:
    """Point estimate and uncertainty summary returned by estimator functions.

Attributes:
    value: Estimated quantity.
    standard_error: Estimated standard error of the point estimate.
    confidence_interval: Two-sided confidence interval as ``(lower, upper)``.
    samples: Number of observations used in the estimate.

The interval method depends on the estimator. Mean and integral estimates use
a normal approximation, while probability estimates use a Wilson score
interval.
"""

    value: float
    standard_error: float
    confidence_interval: tuple[float, float]
    samples: int


def _validate_samples(samples: int, *, minimum: int = 2) -> int:
    """Validate and return an integer sample count."""
    if isinstance(samples, (bool, np.bool_)) or not isinstance(
        samples, (int, np.integer)
    ):
        raise ValueError("samples must be an integer")
    samples = int(samples)
    if samples < minimum:
        raise ValueError(f"samples must be at least {minimum}")
    return samples


def _validate_confidence(confidence: float) -> float:
    """Validate and return a confidence level."""
    try:
        confidence = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be between 0 and 1") from exc
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return confidence


def _as_real_array(values: np.ndarray, name: str) -> np.ndarray:
    """Convert numeric observations to float without discarding complex parts."""
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real-valued observations")
    if not (
        np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.bool_)
    ):
        raise ValueError(f"{name} must contain numeric observations")
    try:
        result = np.asarray(array, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric observations") from exc
    return result


def _interval(
    value: float, standard_error: float, confidence: float
) -> tuple[float, float]:
    """Return a two-sided normal-approximation confidence interval."""
    confidence = _validate_confidence(confidence)
    if not np.isfinite(value):
        raise ValueError("value must be finite")
    if not np.isfinite(standard_error) or standard_error < 0:
        raise ValueError("standard_error must be finite and non-negative")

    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    margin = z * standard_error
    return (float(value - margin), float(value + margin))


def _wilson_interval(
    successes: float, samples: int, confidence: float
) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion."""
    confidence = _validate_confidence(confidence)
    if isinstance(samples, (bool, np.bool_)) or not isinstance(
        samples, (int, np.integer)
    ):
        raise ValueError("samples must be a non-negative integer")
    samples = int(samples)
    if samples < 0:
        raise ValueError("samples must be a non-negative integer")

    if not np.isfinite(successes) or successes < 0 or successes > samples:
        raise ValueError("successes must be between 0 and samples")
    if samples == 0:
        if successes != 0:
            raise ValueError("successes must be zero when samples is zero")
        return (0.0, 1.0)

    p = successes / samples
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    z2 = z * z
    denominator = 1.0 + z2 / samples
    centre = (p + z2 / (2.0 * samples)) / denominator
    margin = (
        z
        / denominator
        * np.sqrt(p * (1.0 - p) / samples + z2 / (4.0 * samples**2))
    )

    # Preserve exact probability boundaries; floating-point subtraction can
    # otherwise produce a tiny positive lower bound when successes == 0.
    lower = 0.0 if successes == 0 else max(0.0, centre - margin)
    upper = 1.0 if successes == samples else min(1.0, centre + margin)
    return (float(lower), float(upper))


def _check_observations(
    values: np.ndarray, samples: int, name: str
) -> np.ndarray:
    """Require exactly one finite, real numeric observation per sample."""
    values = _as_real_array(values, name)
    if values.shape != (samples,):
        raise ValueError(f"{name} must return one value per sample")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} returned non-finite values (NaN or Inf)")
    return values

def _check_samples(values: np.ndarray, samples: int) -> np.ndarray:
    """Validate samples returned by a sampler."""
    values = _as_real_array(values, "sampler output")

    if values.ndim == 0 or values.shape[0] != samples:
        raise ValueError(
            "sampler must return exactly one sample per requested observation"
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("sampler returned non-finite values (NaN or Inf)")

    return values

def _summarise(values: np.ndarray, confidence: float = 0.95, backend: str = "auto") -> Estimate:
    """Summarise IID observations using s / sqrt(N) as standard error."""
    values = _as_real_array(values, "Observations")
    confidence = _validate_confidence(confidence)

    if values.ndim != 1 or values.size < 2:
        raise ValueError("At least two one-dimensional observations are required.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Observations must be finite.")

    _backend.validate_backend(backend)
    value, standard_error = _backend.dispatch(
        "estimate_mean",
        backend=backend,
        python_call=lambda: (
            float(np.mean(values)),
            float(np.std(values, ddof=1) / np.sqrt(values.size)),
        ),
        cpp_call=lambda: (
            float(_backend.cpp_function("estimate_mean")(values)),
            float(_backend.cpp_function("estimate_standard_error")(values)),
        ),
    )
    return Estimate(
        value=value,
        standard_error=standard_error,
        confidence_interval=_interval(value, standard_error, confidence),
        samples=int(values.size),
    )


def estimate_mean(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
    backend: str = "auto",
) -> Estimate:
    """Estimate the expectation of a function of sampled inputs.

The sampler generates inputs and ``function`` maps those inputs to one real
observation per sample. The observations are summarised using their sample
mean and the standard error ``s / sqrt(N)``.

Args:
    function: Vectorised function applied to the sampled values. It must return
        a one-dimensional array containing one real value per sample.
    sampler: Callable receiving ``(samples, rng)`` and returning the sampled
        inputs. Its first dimension must equal the requested sample count.
    samples: Number of observations; must be an integer of at least two.
    seed: Optional seed used to create the NumPy random generator.
    confidence: Confidence level strictly between zero and one.
    backend: Backend selection for supported summary calculations:
        ``"auto"``, ``"python"`` or ``"cpp"``.

Returns:
    Estimate: Sample mean, estimated standard error, normal-approximation
    confidence interval and sample count.

Raises:
    ValueError: If the sample count, confidence level, sampler output or
        function output is invalid, non-real or non-finite.
"""
    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)
    rng = np.random.default_rng(seed)
    sampled_values = _check_samples(sampler(samples, rng), samples)
    observations = _check_observations(
        function(sampled_values), samples, "function"
    )
    return _summarise(observations, confidence, backend=backend)


def estimate_variance(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    """Estimate the variance of a function of sampled inputs.

The function is evaluated once for each sampled input. The returned point
estimate is the unbiased sample variance (using ``ddof=1``). Its standard
error uses a plug-in asymptotic estimate based on the empirical fourth
central moment.

Args:
    function: Vectorised function returning one real observation per sample.
    sampler: Callable receiving ``(samples, rng)`` and returning sampled inputs.
    samples: Number of observations; must be an integer of at least two.
    seed: Optional seed used to create the NumPy random generator.
    confidence: Confidence level strictly between zero and one.

Returns:
    Estimate: Sample variance, estimated standard error, normal-approximation
    confidence interval and sample count.

Raises:
    ValueError: If inputs, sampler output or function output are invalid.

Notes:
    The standard-error approximation assumes a finite fourth central moment.
    The resulting interval is asymptotic, not an exact small-sample interval.
"""
    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)
    rng = np.random.default_rng(seed)
    sampled_values = _check_samples(sampler(samples, rng), samples)
    observations = _check_observations(
        function(sampled_values), samples, "function"
    )

    variance = float(np.var(observations, ddof=1))
    fourth_moment = float(np.mean((observations - observations.mean()) ** 4))
    variance_of_variance = max(fourth_moment - variance**2, 0.0)
    standard_error = float(np.sqrt(variance_of_variance / samples))

    return Estimate(
        value=variance,
        standard_error=standard_error,
        confidence_interval=_interval(variance, standard_error, confidence),
        samples=samples,
    )


def estimate_probability(
    event: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    """Estimate the probability that an event occurs.

The event is evaluated for each sampled input and must return one boolean or
zero/one value per sample. The point estimate is the observed proportion of
successes. The confidence interval is the Wilson score interval.

Args:
    event: Vectorised event function returning a one-dimensional array of
        booleans or values equal to zero or one.
    sampler: Callable receiving ``(samples, rng)`` and returning sampled inputs.
    samples: Number of observations; must be an integer of at least two.
    seed: Optional seed used to create the NumPy random generator.
    confidence: Confidence level strictly between zero and one.

Returns:
    Estimate: Estimated probability, binomial standard error, Wilson score
    confidence interval and sample count.

Raises:
    ValueError: If the sample count, confidence, sampler output or event output
        is invalid.
"""
    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)
    rng = np.random.default_rng(seed)

    sampled_values = _check_samples(sampler(samples, rng), samples)
    raw_event = event(sampled_values)
    event_values = np.asarray(raw_event)

    if event_values.shape != (samples,):
        raise ValueError("event must return one value per sample")
    if np.iscomplexobj(event_values):
        raise ValueError("event must return boolean or 0/1 values")
    if not np.all(np.isin(event_values, [0, 1, False, True])):
        raise ValueError("event must return boolean or 0/1 values")

    observations = event_values.astype(float)
    value = float(observations.mean())
    successes = int(observations.sum())
    standard_error = float(np.sqrt(value * (1.0 - value) / samples))

    return Estimate(
        value=value,
        standard_error=standard_error,
        confidence_interval=_wilson_interval(successes, samples, confidence),
        samples=samples,
    )


def integrate(
    function: Callable[[np.ndarray], np.ndarray],
    lower: float,
    upper: float,
    samples: int = 100_000,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    """Estimate a one-dimensional integral using Monte Carlo sampling.

Uniform samples are drawn over ``[lower, upper]``. Function evaluations are
multiplied by the interval width, converting their sample mean into an
estimate of the integral.

Args:
    function: Vectorised integrand, evaluated on a one-dimensional array of
        sampled points. It must return one real value per point.
    lower: Finite lower integration bound.
    upper: Finite upper integration bound, strictly greater than ``lower``.
    samples: Number of Monte Carlo samples; defaults to 100,000.
    seed: Optional seed used to initialise the random generator.
    confidence: Confidence level strictly between zero and one.

Returns:
    Estimate: Integral estimate, estimated standard error, normal-approximation
    confidence interval and sample count.

Raises:
    ValueError: If bounds are not finite real numbers with ``upper > lower``,
        the interval width overflows, or sampling/function inputs are invalid.

Notes:
    This is a plain Monte Carlo estimator. Its uncertainty estimate is based
    on the sampled integrand values.
"""
    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)

    if np.iscomplexobj(lower) or np.iscomplexobj(upper):
        raise ValueError("Integration bounds must be real and finite")
    try:
        lower = float(lower)
        upper = float(upper)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Integration bounds must be real and finite") from exc
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("Require finite bounds with upper > lower")

    width = upper - lower
    if not np.isfinite(width):
        raise ValueError("Integration interval is too large")

    return estimate_mean(
        lambda x: width * np.asarray(function(x)),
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
    """Estimate a multidimensional integral over an axis-aligned box.

Uniform samples are drawn independently across the box. The integrand values
are multiplied by the box volume before being averaged.

Args:
    function: Vectorised integrand. It receives an array with shape
        ``(samples, dimension)`` and must return one real value per sample.
    lower: One-dimensional sequence or array of finite lower bounds.
    upper: One-dimensional sequence or array of finite upper bounds. It must
        have the same shape as ``lower`` and every upper bound must be larger.
    samples: Number of Monte Carlo samples; defaults to 100,000.
    seed: Optional seed used to initialise the random generator.
    confidence: Confidence level strictly between zero and one.

Returns:
    Estimate: Integral estimate, estimated standard error, normal-approximation
    confidence interval and sample count.

Raises:
    ValueError: If bounds are empty, non-finite, incompatible, unordered, or
        produce an overflowing volume, or if sampling/function inputs are
        invalid.
"""
    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)

    lower = _as_real_array(lower, "lower bounds")
    upper = _as_real_array(upper, "upper bounds")

    lower = np.atleast_1d(lower)
    upper = np.atleast_1d(upper)

    if lower.ndim != 1 or upper.ndim != 1:
        raise ValueError("lower and upper must be one-dimensional")
    if lower.size == 0:
        raise ValueError("bounds cannot be empty")
    if lower.shape != upper.shape:
        raise ValueError("lower and upper must have the same shape")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("Require finite bounds")
    if np.any(upper <= lower):
        raise ValueError(
            "All upper bounds must be strictly greater than lower bounds"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        volume = float(np.prod(upper - lower))
    if not np.isfinite(volume):
        raise ValueError("Volume is too large; numerical overflow occurred")

    def uniform_sampler(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(lower, upper, size=(n, lower.size))

    return estimate_mean(
        lambda x: volume * np.asarray(function(x)),
        uniform_sampler,
        samples,
        seed,
        confidence,
    )


class SequentialMean:
    """Online mean and variance accumulator using Welford's algorithm.

Observations can be added incrementally, either individually or in
one-dimensional batches. The accumulator maintains the observation count,
running mean and sum of squared deviations without storing all observations.

This class does not run a simulation or choose a stopping point. The caller
controls data collection and decides when to stop.

Args:
    confidence: Confidence level used by :meth:`result`; must be strictly
        between zero and one.

Attributes:
    confidence: Configured confidence level.
    n: Total number of observations added.
    mean: Running arithmetic mean.
    M2: Running sum of squared deviations from the current mean.

Notes:
    The result interval uses a normal approximation. For small samples, this
    may be less appropriate than an interval based on the Student's t
    distribution.
"""

    def __init__(self, confidence: float = 0.95):
        self.confidence = _validate_confidence(confidence)
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, values: np.ndarray | float) -> None:
        """Add a scalar observation or a one-dimensional batch of observations.

The batch is incorporated using Welford's parallel update formula. Existing
accumulator state is updated in place; observations are not retained.

Args:
    values: A finite real numeric scalar or non-empty one-dimensional array.

Raises:
    ValueError: If the input is empty, multidimensional, non-numeric,
        complex-valued or contains non-finite observations.
"""
        array = np.asarray(values)

        if np.iscomplexobj(array):
            raise ValueError("Observations must be real-valued")
        if array.size == 0:
            raise ValueError("Cannot update with an empty batch.")
        if array.ndim > 1:
            raise ValueError("Observations must be one-dimensional.")
        if not (
            np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.bool_)
        ):
            raise ValueError("Observations must be numeric.")

        try:
            array = np.asarray(array, dtype=float).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Observations must be numeric.") from exc
        if not np.all(np.isfinite(array)):
            raise ValueError("Observations must be finite.")

        batch_n = int(array.size)
        batch_mean = float(np.mean(array))
        batch_M2 = float(np.sum((array - batch_mean) ** 2))

        delta = batch_mean - self.mean
        total_n = self.n + batch_n

        self.mean += delta * batch_n / total_n
        self.M2 += batch_M2 + delta**2 * self.n * batch_n / total_n
        self.n = total_n

    @property
    def variance(self) -> float:
        """Return the sample variance of all accumulated observations.

Returns:
    float: Bessel-corrected sample variance, calculated using ``M2 / (n - 1)``.

Raises:
    ValueError: If fewer than two observations have been accumulated.
"""
        if self.n < 2:
            raise ValueError("At least two observations are required for variance")
        return float(self.M2 / (self.n - 1))

    @property
    def standard_error(self) -> float:
        """Return the estimated standard error of the accumulated mean.

Returns:
    float: Sample standard deviation divided by the square root of the
    accumulated observation count.

Raises:
    ValueError: If fewer than two observations have been accumulated.
"""
        if self.n < 2:
            raise ValueError(
                "At least two observations are required for standard error"
            )
        return float(np.sqrt(self.variance / self.n))

    def result(self) -> Estimate:
        """Create an estimate summary from the accumulated observations.

The confidence interval is calculated using a normal approximation and the
configured confidence level.

Returns:
    Estimate: Current mean, estimated standard error, confidence interval
    and total observation count.

Raises:
    ValueError: If fewer than two observations have been accumulated.
"""
        if self.n < 2:
            raise ValueError("At least two observations are required for an estimate")
        standard_error = self.standard_error
        return Estimate(
            value=float(self.mean),
            standard_error=standard_error,
            confidence_interval=_interval(
                self.mean, standard_error, self.confidence
            ),
            samples=self.n,
        )
