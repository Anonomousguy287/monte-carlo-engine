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
    """Convert output to a finite real-valued sample vector."""
    values = np.asarray(values)

    if np.iscomplexobj(values):
        raise ValueError(f"{name} must contain real values")

    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain numeric values") from exc

    if values.shape != (samples,):
        raise ValueError(
            f"{name} must return a 1D array of shape ({samples},)"
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} returned non-finite values")

    return values


def _summarise(values: np.ndarray, confidence: float) -> Estimate:
    """Calculate the estimate, standard error, and normal confidence interval."""
    values = np.asarray(values)

    if np.iscomplexobj(values):
        raise ValueError("Observations must contain real values")

    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("Observations must be numeric") from exc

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

    If pilot_samples is provided, the control coefficient is estimated
    from an independent pilot sample.

    Otherwise, the coefficient is estimated from the main sample, which
    can introduce finite-sample bias.

    Pilot observations are additional and are not included in samples.
    """
    _validate_samples(samples)
    _validate_confidence(confidence)

    if not np.isscalar(control_mean) or np.iscomplexobj(control_mean):
        raise ValueError("control_mean must be a finite real scalar")

    if not np.isfinite(control_mean):
        raise ValueError("control_mean must be a finite real scalar")

    if not callable(function):
        raise TypeError("function must be callable")
    if not callable(control):
        raise TypeError("control must be callable")
    if not callable(sampler):
        raise TypeError("sampler must be callable")

    if pilot_samples is not None:
        _validate_samples(pilot_samples, "pilot_samples")

    rng = np.random.default_rng(seed)
    c = None

    if pilot_samples is not None:
        x_pilot = _as_sample_vector(
            sampler(pilot_samples, rng),
            pilot_samples,
            "sampler",
        )
        y_pilot = _as_sample_vector(
            function(x_pilot),
            pilot_samples,
            "function",
        )
        z_pilot = _as_sample_vector(
            control(x_pilot),
            pilot_samples,
            "control",
        )

        with np.errstate(over="ignore", invalid="ignore"):
            var_z_pilot = float(np.var(z_pilot, ddof=1))

            if np.isinf(var_z_pilot):
                raise FloatingPointError("Pilot sample variance overflowed")

            if var_z_pilot > 0.0:
                cov_pilot = float(
                    np.cov(y_pilot, z_pilot, ddof=1)[0, 1]
                )
                c = cov_pilot / var_z_pilot
            else:
                c = 0.0

        if not np.isfinite(c):
            raise FloatingPointError(
                "Pilot sample produced a non-finite control coefficient"
            )

    x = _as_sample_vector(
        sampler(samples, rng),
        samples,
        "sampler",
    )
    y = _as_sample_vector(
        function(x),
        samples,
        "function",
    )
    z = _as_sample_vector(
        control(x),
        samples,
        "control",
    )

    if c is None:
        with np.errstate(over="ignore", invalid="ignore"):
            var_z = float(np.var(z, ddof=1))

            if np.isinf(var_z):
                raise FloatingPointError("Main sample variance overflowed")

            if var_z > 0.0:
                covariance = float(np.cov(y, z, ddof=1)[0, 1])
                c = covariance / var_z
            else:
                c = 0.0

        if not np.isfinite(c):
            raise FloatingPointError(
                "Main sample produced a non-finite control coefficient"
            )

    with np.errstate(over="ignore", invalid="ignore"):
        adjusted_values = y - c * (z - control_mean)

    if not np.all(np.isfinite(adjusted_values)):
        raise FloatingPointError(
            "Control variate adjustment produced non-finite values"
        )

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

    Both PDFs must be non-negative, finite, and represent densities with
    respect to the same measure. The proposal must cover the support of
    the target distribution.

    The support condition is checked at the sampled points. This cannot
    prove that the proposal covers the entire target support.

    Raises:
        ValueError: If densities are invalid or the proposal density is zero
            at a sampled point where the target density is positive.
        FloatingPointError: If importance weights or weighted observations
            overflow or become non-finite.
    """
    _validate_samples(samples)
    _validate_confidence(confidence)

    if not callable(function):
        raise TypeError("function must be callable")
    if not callable(target_pdf):
        raise TypeError("target_pdf must be callable")
    if not callable(proposal_pdf):
        raise TypeError("proposal_pdf must be callable")
    if not callable(sampler):
        raise TypeError("sampler must be callable")

    rng = np.random.default_rng(seed)

    x = _as_sample_vector(
        sampler(samples, rng),
        samples,
        "sampler",
    )

    target_vals = _as_sample_vector(
        target_pdf(x),
        samples,
        "target_pdf",
    )
    proposal_vals = _as_sample_vector(
        proposal_pdf(x),
        samples,
        "proposal_pdf",
    )

    if np.any(target_vals < 0.0):
        raise ValueError("target_pdf must be non-negative")

    if np.any(proposal_vals < 0.0):
        raise ValueError("proposal_pdf must be non-negative")

    if np.any((proposal_vals == 0.0) & (target_vals > 0.0)):
        raise ValueError(
            "Proposal density is zero where target density is positive. "
            "Use a proposal that covers the target support."
        )

    weights = np.zeros(samples, dtype=float)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        np.divide(
            target_vals,
            proposal_vals,
            out=weights,
            where=proposal_vals > 0.0,
        )

    if not np.all(np.isfinite(weights)):
        raise FloatingPointError(
            "Importance weights overflowed or became non-finite"
        )

    function_values = _as_sample_vector(
        function(x),
        samples,
        "function",
    )

    with np.errstate(over="ignore", invalid="ignore"):
        weighted_values = function_values * weights

    if not np.all(np.isfinite(weighted_values)):
        raise FloatingPointError(
            "Weighted observations overflowed or became non-finite"
        )

    return _summarise(weighted_values, confidence)

