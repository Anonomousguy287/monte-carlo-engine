"""Variance reduction techniques for Monte Carlo estimation."""

from statistics import NormalDist
from typing import Callable
from numbers import Integral

import numpy as np

from .estimators import Estimate


def _validate_samples(samples: int, name: str = "samples") -> None:
    """Validate a Monte Carlo sample count."""
    if isinstance(samples, bool) or not isinstance(samples, Integral) or samples < 2:
        raise ValueError(f"{name} must be an integer of at least 2")


def _validate_confidence(confidence: float) -> None:
    """Validate a two-sided confidence level."""
    if not np.isscalar(confidence) or not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")


def _as_sample_vector(values, samples: int, name: str) -> np.ndarray:
    """Convert output to an array and require one value per sample."""
    values = np.asarray(values, dtype=float)
    if values.shape != (samples,):
        raise ValueError(f"{name} must return a 1D array of shape ({samples},)")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} returned non-finite values")
    return values


def _summarise(values: np.ndarray, confidence: float) -> Estimate:
    """Calculate the estimate, standard error, and normal confidence interval."""
    values = np.asarray(values, dtype=float)

    _validate_confidence(confidence)

    if values.ndim != 1:
        raise ValueError("Observations must be a 1D array")
    if not np.all(np.isfinite(values)):
        raise ValueError("Observations contain non-finite values (NaN or Inf)")

    n = len(values)
    if n < 2:
        raise ValueError("At least 2 observations are required")

    value = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(n))

    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    interval = (value - z * se, value + z * se)

    return Estimate(value, se, interval, n)


def estimate_antithetic_uniform(
    function: Callable[[np.ndarray], np.ndarray],
    transform: Callable[[np.ndarray], np.ndarray],
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    """Estimate E[function(X)] using antithetic variates.

    ``transform`` maps uniform samples U in [0, 1] to samples from the
    target distribution, typically using its inverse CDF.

    ``samples`` is the total number of function evaluations and must be
    even. The returned estimate is based on ``samples / 2`` pair averages.
    Variance reduction is not guaranteed for every function; it is most
    effective when the function is monotonic.
    """
    _validate_samples(samples)
    _validate_confidence(confidence)

    if samples % 2 != 0:
        raise ValueError("samples must be even for antithetic variates")

    rng = np.random.default_rng(seed)
    half_samples = samples // 2

    u = rng.random(half_samples)
    u_anti = 1.0 - u

    x1 = _as_sample_vector(transform(u), half_samples, "transform")
    x2 = _as_sample_vector(transform(u_anti), half_samples, "transform")

    y1 = _as_sample_vector(function(x1), half_samples, "function")
    y2 = _as_sample_vector(function(x2), half_samples, "function")

    # Each pair average is one independent observation.
    y_avg = 0.5 * (y1 + y2)

    return _summarise(y_avg, confidence)


def estimate_control_variates(
    function: Callable[[np.ndarray], np.ndarray],
    control: Callable[[np.ndarray], np.ndarray],
    control_mean: float,
    sampler: Callable[[int, np.random.Generator], np.ndarray],
    samples: int,
    pilot_samples: int | None = None,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    """Estimate E[function(X)] using a control variate with known mean.

    If ``pilot_samples`` is supplied, the control coefficient is estimated
    from an independent pilot sample. Otherwise it is estimated from the
    main sample.
    """
    _validate_samples(samples)
    _validate_confidence(confidence)

    if not np.isscalar(control_mean) or not np.isfinite(control_mean):
        raise ValueError("control_mean must be finite")

    if pilot_samples is not None:
        _validate_samples(pilot_samples, "pilot_samples")

    rng = np.random.default_rng(seed)

    # Estimate the control coefficient using an independent pilot run,
    # when requested.
    if pilot_samples is not None:
        x_pilot = _as_sample_vector(
            sampler(pilot_samples, rng), pilot_samples, "sampler"
        )
        y_pilot = _as_sample_vector(
            function(x_pilot), pilot_samples, "function"
        )
        z_pilot = _as_sample_vector(
            control(x_pilot), pilot_samples, "control"
        )

        cov_pilot = np.cov(y_pilot, z_pilot)
        var_z_pilot = cov_pilot[1, 1]
        c = cov_pilot[0, 1] / var_z_pilot if var_z_pilot > 0 else 0.0
    else:
        c = None

    # Generate the main sample.
    x = _as_sample_vector(sampler(samples, rng), samples, "sampler")
    y = _as_sample_vector(function(x), samples, "function")
    z = _as_sample_vector(control(x), samples, "control")

    # If there was no pilot run, estimate c from the main sample.
    if c is None:
        cov_matrix = np.cov(y, z)
        var_z = cov_matrix[1, 1]
        c = cov_matrix[0, 1] / var_z if var_z > 0 else 0.0

    adjusted_values = y - c * (z - control_mean)

    return _summarise(adjusted_values, confidence)


def estimate_importance_sampling(
    function: Callable[[np.ndarray], np.ndarray],
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal_pdf: Callable[[np.ndarray], np.ndarray],
    sampler: Callable[[int, np.random.Generator], np.ndarray],
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:
    """Estimate an expectation using importance sampling.

    Samples are drawn from the proposal distribution and weighted by
    target_pdf(x) / proposal_pdf(x).
    """
    _validate_samples(samples)
    _validate_confidence(confidence)

    rng = np.random.default_rng(seed)
    x = _as_sample_vector(sampler(samples, rng), samples, "sampler")

    target_vals = _as_sample_vector(target_pdf(x), samples, "target_pdf")
    proposal_vals = _as_sample_vector(proposal_pdf(x), samples, "proposal_pdf")

    if np.any(target_vals < 0) or np.any(proposal_vals < 0):
        raise ValueError("PDFs must be non-negative")

    # A target-positive region with zero proposal density cannot be sampled.
    if np.any((proposal_vals == 0) & (target_vals > 0)):
        raise ValueError(
            "Proposal density is zero where target density is positive. "
            "Use a proposal with heavier tails."
        )

    # Avoid division by zero where both densities are zero.
    weights = np.zeros(samples, dtype=float)
    np.divide(target_vals, proposal_vals, out=weights, where=proposal_vals > 0)

    function_values = _as_sample_vector(function(x), samples, "function")
    weighted_values = function_values * weights

    return _summarise(weighted_values, confidence)
