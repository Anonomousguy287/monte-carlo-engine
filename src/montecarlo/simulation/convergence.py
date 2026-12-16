
"""Convergence diagnostics and statistical analysis for Monte Carlo simulations."""

from collections.abc import Mapping, Sequence

import numpy as np

from .. import _backend


def _as_1d_array(values: np.ndarray, name: str = "values") -> np.ndarray:
    """Convert input to a finite, one-dimensional float array."""
    values = np.asarray(values, dtype=float)

    if values.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")

    return values

def _validate_native_history(values, expected_size, function_name):
    """Validate the output of a native cumulative-history function."""
    result = np.asarray(values, dtype=float)

    if result.ndim != 1 or len(result) != expected_size:
        raise ValueError(
            f"Native {function_name} returned an unexpected output length."
        )

    if not np.all(np.isfinite(result)):
        raise ValueError(
            f"Native {function_name} returned non-finite values."
        )

    return result

# General IID Monte Carlo diagnostics

def running_mean(values: np.ndarray, backend: str = "auto") -> np.ndarray:
    """Calculate the cumulative mean of an array."""
    _backend.validate_backend(backend)
    values = _as_1d_array(values)

    if len(values) == 0:
        return _backend.dispatch(
            "running_mean_history",
            backend=backend,
            python_call=lambda: np.array([], dtype=float),
            cpp_call=None,
        )

    return _backend.dispatch(
        "running_mean_history",
        backend=backend,
        python_call=lambda: np.cumsum(values) / np.arange(1, len(values) + 1),
        cpp_call=lambda: _validate_native_history(
            _backend.cpp_function("running_mean_history")(values),
            len(values),
            "running_mean",
        ),
    )

def running_variance(values: np.ndarray, backend: str = "auto") -> np.ndarray:
    """
    Calculate the cumulative sample variance using Welford's algorithm.

    Uses Bessel's correction (ddof=1). The first variance is zero because
    a sample variance cannot be calculated from one observation.
    """
    _backend.validate_backend(backend)
    values = _as_1d_array(values)

    n = len(values)
    variance = np.zeros(n, dtype=float)

    mean = 0.0
    sum_squared_deviations = 0.0

    for i, value in enumerate(values):
        count = i + 1
        delta = value - mean
        mean += delta / count
        delta_after_update = value - mean

        sum_squared_deviations += delta * delta_after_update

        if count > 1:
            variance[i] = sum_squared_deviations / (count - 1)

    return _backend.dispatch(
        "running_variance_history",
        backend=backend,
        python_call=lambda: variance,
        cpp_call=(
            lambda: _validate_native_history(
                _backend.cpp_function("running_variance_history")(values),
                n,
                "running_variance",
            )
        ) if n >= 2 else None,
    )

def running_standard_error(values: np.ndarray, backend: str = "auto") -> np.ndarray:
    """Calculate the cumulative standard error of the mean."""
    _backend.validate_backend(backend)
    values = _as_1d_array(values)

    variance = running_variance(values, backend=backend)
    n = np.arange(1, len(values) + 1)

    return np.sqrt(variance / n)


def confidence_interval_evolution(
    values: np.ndarray,
    confidence: float = 0.95,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate evolving normal-approximation confidence interval bounds.

    Returns:
        Tuple containing lower and upper confidence interval bounds.
    """
    _backend.validate_backend(backend)
    values = _as_1d_array(values)

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    means = running_mean(values, backend=backend)
    standard_errors = running_standard_error(values, backend=backend)

    if len(values) == 0:
        return means.copy(), means.copy()

    from statistics import NormalDist

    z = NormalDist().inv_cdf(0.5 + confidence / 2)

    lower = means - z * standard_errors
    upper = means + z * standard_errors

    # No sample variance can be estimated from one observation.
    lower[0] = means[0]
    upper[0] = means[0]

    return lower, upper


def check_running_mean_stability(
    values: np.ndarray,
    rel_tolerance: float = 0.01,
    abs_tolerance: float = 1e-6,
    window: int = 1000,
) -> bool:
    """
    Heuristically check whether the running mean has stabilised.

    Compares the means of two consecutive windows. This is a diagnostic
    heuristic, not proof of statistical convergence.
    """
    values = _as_1d_array(values)

    if rel_tolerance < 0 or abs_tolerance < 0:
        raise ValueError("Tolerances must be non-negative")

    if window < 1:
        raise ValueError("window must be at least 1")

    if len(values) < 2 * window:
        return False

    recent = values[-2 * window:]

    first_mean = np.mean(recent[:window])
    second_mean = np.mean(recent[window:])

    difference = abs(first_mean - second_mean)
    scale = max(abs(first_mean), abs(second_mean))

    return bool(
        difference <= abs_tolerance
        or difference <= rel_tolerance * scale
    )


# Convergence-rate analysis

def convergence_rate(
    sample_sizes: np.ndarray,
    errors: np.ndarray,
    backend: str = "auto",
) -> float:
    """
    Estimate the convergence rate from a log-log regression.

    Assumes error approximately follows:

        error = C * N^(-rate)

    Returns the estimated positive convergence rate.
    """
    _backend.validate_backend(backend)
    sample_sizes = _as_1d_array(sample_sizes, "sample_sizes")
    errors = _as_1d_array(errors, "errors")

    if len(sample_sizes) != len(errors):
        raise ValueError("sample_sizes and errors must have equal lengths")

    if len(sample_sizes) < 2:
        raise ValueError("At least two observations are required")

    if np.any(sample_sizes <= 0):
        raise ValueError("Sample sizes must be positive")

    if np.any(errors <= 0):
        raise ValueError("Errors must be positive")

    return float(_backend.dispatch(
        "estimate_convergence_rate",
        backend=backend,
        python_call=lambda: -np.polyfit(np.log(sample_sizes), np.log(errors), deg=1)[0],
        cpp_call=lambda: _backend.cpp_function("estimate_convergence_rate")(sample_sizes, errors),
    ))



def error_vs_sample_size(
    values: np.ndarray,
    true_value: float,
    sample_sizes: np.ndarray | None = None,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate absolute estimation error at selected sample sizes.

    Returns:
        Tuple containing sample sizes and absolute errors.
    """
    _backend.validate_backend(backend)
    values = _as_1d_array(values)

    if not np.isfinite(true_value):
        raise ValueError("true_value must be finite")

    n = len(values)

    if n == 0:
        raise ValueError("values cannot be empty")

    if sample_sizes is None:
        count = min(50, n)
        sample_sizes = np.unique(
            np.geomspace(1, n, num=count).astype(int)
        )
    else:
        sample_sizes = np.asarray(sample_sizes, dtype=int)

    if sample_sizes.ndim != 1 or len(sample_sizes) == 0:
        raise ValueError("sample_sizes must be a non-empty 1D array")

    if np.any(sample_sizes < 1) or np.any(sample_sizes > n):
        raise ValueError("Sample sizes must be between 1 and len(values)")

    if np.any(np.diff(sample_sizes) <= 0):
        raise ValueError("Sample sizes must be strictly increasing")

    means = running_mean(values, backend=backend)
    errors = np.abs(means[sample_sizes - 1] - true_value)

    def _native_points():
        points = list(
            _backend.cpp_function("error_vs_sample_size")(
                sample_sizes, errors
            )
        )

        native_sizes = np.asarray(
            [point.sample_size for point in points],
            dtype=int,
        )
        native_errors = np.asarray(
            [point.error for point in points],
            dtype=float,
        )

        if len(native_sizes) != len(sample_sizes):
            raise ValueError(
                "Native error_vs_sample_size returned an unexpected "
                "number of points."
            )

        if not np.array_equal(native_sizes, sample_sizes):
            raise ValueError(
                "Native error_vs_sample_size returned unexpected "
                "sample sizes or incorrect ordering."
            )

        if not np.all(np.isfinite(native_errors)):
            raise ValueError(
                "Native error_vs_sample_size returned non-finite errors."
            )

        return native_sizes, native_errors

    return _backend.dispatch(
        "error_vs_sample_size",
        backend=backend,
        python_call=lambda: (sample_sizes, errors),
        cpp_call=_native_points,
    )


# Variance reduction comparisons

def compare_variance_reduction(
    estimates: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, float]:
    """
    Compare the sample variance of repeated estimates from different methods.

    Each mapping value should contain repeated estimates produced using
    the corresponding simulation method.
    """
    if not estimates:
        raise ValueError("At least one estimation method is required")

    results = {}

    for method, samples in estimates.items():
        samples = _as_1d_array(samples, f"estimates[{method!r}]")

        if len(samples) < 2:
            raise ValueError(
                f"Method {method!r} requires at least two estimates"
            )

        results[method] = float(np.var(samples, ddof=1))

    return results


# Simulation repeatability

def check_repeatability(
    results: Sequence[np.ndarray | float | int],
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> bool:
    """
    Check whether repeated simulation results agree within tolerances.

    The results should be generated using the same simulation settings
    and random seed when deterministic repeatability is expected.
    """
    if len(results) < 2:
        raise ValueError("At least two results are required")

    if rtol < 0 or atol < 0:
        raise ValueError("Tolerances must be non-negative")

    reference = np.asarray(results[0], dtype=float)

    if not np.all(np.isfinite(reference)):
        raise ValueError("Results must contain only finite values")

    for result in results[1:]:
        current = np.asarray(result, dtype=float)

        if not np.all(np.isfinite(current)):
            raise ValueError("Results must contain only finite values")

        if current.shape != reference.shape:
            return False

        if not np.allclose(
            reference,
            current,
            rtol=rtol,
            atol=atol,
        ):
            return False

    return True


# MCMC-specific diagnostics

def gelman_rubin(chains: np.ndarray) -> float:
    """
    Calculate the classical Gelman-Rubin R-hat diagnostic.

    Args:
        chains: Array with shape (num_chains, num_samples).

    Values close to 1 indicate agreement between and within chains.
    This is the classical R-hat statistic, not the modern split-R-hat.
    """
    chains = np.asarray(chains, dtype=float)

    if chains.ndim != 2:
        raise ValueError(
            "chains must be a 2D array (num_chains, num_samples)"
        )

    if not np.all(np.isfinite(chains)):
        raise ValueError("chains must contain only finite values")

    num_chains, num_samples = chains.shape

    if num_chains < 2 or num_samples < 2:
        raise ValueError(
            "Require at least 2 chains and 2 samples per chain"
        )

    chain_means = np.mean(chains, axis=1)

    between_variance = (
        num_samples * np.var(chain_means, ddof=1)
    )

    within_variance = np.mean(
        np.var(chains, axis=1, ddof=1)
    )

    if within_variance == 0:
        if between_variance == 0:
            return 1.0

        return float("inf")

    estimated_variance = (
        ((num_samples - 1) / num_samples) * within_variance
        + between_variance / num_samples
    )

    return float(np.sqrt(estimated_variance / within_variance))
