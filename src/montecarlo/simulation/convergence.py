"""Convergence and diagnostic utilities for Monte Carlo simulation.

Provides cumulative estimate histories, confidence-interval evolution,
empirical convergence analysis, variance comparisons, repeatability checks
and the classical Gelman-Rubin R-hat statistic.

These diagnostics help assess simulation behaviour but do not prove that a
simulation has converged.
"""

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
    """Calculate the cumulative arithmetic mean of a sequence of observations.
    
    For each position ``n``, the result contains the mean of the first ``n``
    values. The output therefore has the same length as ``values``.
    
    Args:
        values: One-dimensional sequence of finite numeric observations.
        backend: Execution backend: ``"auto"``, ``"python"`` or ``"cpp"``.
            ``"auto"`` uses a compatible native implementation when available.
    
    Returns:
        A one-dimensional NumPy array containing the cumulative means. An empty
        input produces an empty array.
    
    Raises:
        ValueError: If ``values`` is not one-dimensional or contains non-finite
            values, or if ``backend`` is invalid.
        RuntimeError: If the C++ backend is explicitly requested but unavailable
            or does not provide this operation.
    
    Notes:
        The cumulative mean at index ``n - 1`` is based on the first ``n``
        observations, not a rolling window."""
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
    """Calculate the cumulative sample variance using Welford's algorithm.
    
    The variance at each position is calculated from all observations up to
    that position. Bessel's correction is used (``ddof=1``). The first value
    is defined as zero because one observation is insufficient to estimate
    sample variance.
    
    Args:
        values: One-dimensional sequence of finite numeric observations.
        backend: Execution backend: ``"auto"``, ``"python"`` or ``"cpp"``.
    
    Returns:
        A one-dimensional NumPy array of cumulative sample variances, with the
        same length as ``values``. Empty input produces an empty array.
    
    Raises:
        ValueError: If ``values`` is not one-dimensional or contains non-finite
            values, or if ``backend`` is invalid.
        RuntimeError: If the requested native operation is unavailable.
    
    Notes:
        Welford's online update avoids directly subtracting large, similar
        quantities when calculating variance."""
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
    """Calculate the cumulative standard error of the sample mean.
    
    At each position, the standard error is calculated from the cumulative
    sample variance divided by the number of observations, then square-rooted.
    
    Args:
        values: One-dimensional sequence of finite numeric observations.
        backend: Execution backend: ``"auto"``, ``"python"`` or ``"cpp"``.
    
    Returns:
        A one-dimensional NumPy array containing the cumulative standard errors.
        The first value is zero because the first cumulative sample variance is
        defined as zero.
    
    Raises:
        ValueError: If ``values`` is not one-dimensional or contains non-finite
            values, or if ``backend`` is invalid.
        RuntimeError: If a required native operation is unavailable.
    
    Notes:
        This calculation describes the standard error of the mean under the
        usual independent, identically distributed sampling assumptions. It
        does not account for autocorrelation in dependent samples."""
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
    """Calculate cumulative normal-approximation confidence interval bounds.
    
    For every prefix of ``values``, this function calculates its cumulative
    mean and standard error, then forms a two-sided interval using the normal
    critical value associated with ``confidence``.
    
    Args:
        values: One-dimensional sequence of finite numeric observations.
        confidence: Confidence level strictly between zero and one, such as
            ``0.95`` for a 95% interval.
        backend: Execution backend used for supported cumulative calculations.
    
    Returns:
        A pair ``(lower, upper)`` of one-dimensional NumPy arrays. Each array
        has the same length as ``values``. Empty input returns two empty arrays.
    
    Raises:
        ValueError: If ``values`` is invalid or ``confidence`` is not strictly
            between zero and one.
        RuntimeError: If a requested native operation is unavailable.
    
    Notes:
        These are normal-approximation intervals, not Student's t intervals.
        The first interval collapses to the first observation because a sample
        variance cannot be estimated from one value. Their nominal coverage
        relies on the assumptions supporting the normal approximation."""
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
    """Heuristically check whether the running mean has stabilised.
    
    The function compares the means of two adjacent, non-overlapping windows:
    the older window immediately preceding the most recent window, and the
    most recent window. Stability is reported when their absolute difference
    is within either the absolute or relative tolerance.
    
    Args:
        values: One-dimensional sequence of finite numeric observations.
        rel_tolerance: Non-negative relative tolerance for the difference
            between window means.
        abs_tolerance: Non-negative absolute tolerance for the difference
            between window means.
        window: Number of observations in each comparison window; must be
            at least one.
    
    Returns:
        ``True`` if the two window means satisfy either tolerance, otherwise
        ``False``. Returns ``False`` when fewer than ``2 * window`` observations
        are available.
    
    Raises:
        ValueError: If ``values`` is invalid, either tolerance is negative, or
            ``window`` is less than one.
    
    Notes:
        This is a simple stability heuristic. Similar adjacent window means do
        not prove convergence, rule out bias, or establish that the samples are
        independent."""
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
    """Estimate the empirical convergence rate from error measurements.
    
    Fits a straight line to ``log(errors)`` against ``log(sample_sizes)``.
    The fitted slope is negated, corresponding to the model
    ``error approximately equals C * N**(-rate)``.
    
    Args:
        sample_sizes: One-dimensional array of positive sample sizes.
        errors: One-dimensional array of corresponding positive error values.
        backend: Execution backend: ``"auto"``, ``"python"`` or ``"cpp"``.
    
    Returns:
        The estimated positive convergence-rate exponent as a Python float.
    
    Raises:
        ValueError: If the arrays are not one-dimensional, contain non-finite
            values, have different lengths, contain non-positive values, or
            contain fewer than two paired observations.
        RuntimeError: If the requested native operation is unavailable.
    
    Notes:
        The estimate is an empirical log-log regression over the supplied
        points. Its reliability depends on the error measurements and on
        whether a power-law relationship is a reasonable approximation."""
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
    """Calculate absolute cumulative-mean error at selected sample sizes.
    
    The cumulative mean of ``values`` is evaluated at each requested sample
    size, and its absolute difference from ``true_value`` is returned.
    
    Args:
        values: Non-empty one-dimensional sequence of finite observations.
        true_value: Finite reference value against which the estimates are
            compared.
        sample_sizes: Optional strictly increasing one-dimensional sequence
            of integer sample sizes. If omitted, up to 50 approximately
            logarithmically spaced sizes between one and ``len(values)`` are
            selected.
        backend: Execution backend: ``"auto"``, ``"python"`` or ``"cpp"``.
    
    Returns:
        A pair ``(sample_sizes, errors)``. The first array contains the sample
        sizes used and the second contains the corresponding absolute errors.
    
    Raises:
        ValueError: If ``values`` is empty or invalid, ``true_value`` is
            non-finite, or the sample sizes are empty, not strictly increasing,
            or outside the range from one to ``len(values)``.
        RuntimeError: If the requested native operation is unavailable.
    
    Notes:
        The error is measured against the supplied reference value. If that
        value is itself an approximation, the reported errors inherit its
        uncertainty."""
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
    """Compare the sample variances of estimates from multiple methods.
    
    Each mapping entry associates a method name with repeated estimates
    obtained using that method. The function calculates the unbiased sample
    variance of each set of estimates (``ddof=1``).
    
    Args:
        estimates: Mapping from method names to one-dimensional sequences of
            finite numeric estimates. Each sequence must contain at least two
            values.
    
    Returns:
        Dictionary mapping each method name to its sample variance.
    
    Raises:
        ValueError: If the mapping is empty, any estimate sequence is not
            one-dimensional or contains non-finite values, or any method has
            fewer than two estimates.
    
    Notes:
        Lower variance indicates less dispersion among the supplied estimates,
        but does not by itself imply lower bias or lower mean-squared error.
        Comparisons are most informative when methods estimate the same
        quantity under comparable experimental conditions."""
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
    """Check whether repeated simulation results agree within tolerances.
    
    The first result is used as the reference. Every subsequent result must
    have the same shape and be numerically close to it according to
    ``numpy.allclose``.
    
    Args:
        results: Sequence containing at least two scalar or array-like results.
        rtol: Non-negative relative tolerance used for numerical comparison.
        atol: Non-negative absolute tolerance used for numerical comparison.
    
    Returns:
        ``True`` if all results have matching shapes and agree within the
        supplied tolerances; otherwise ``False``.
    
    Raises:
        ValueError: If fewer than two results are supplied, either tolerance
            is negative, or any result contains non-finite values.
    
    Notes:
        For deterministic repeatability checks, generate results with the same
        simulation settings and seed. This function checks numerical agreement;
        it does not identify the cause of any differences."""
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
    """Calculate the classical Gelman-Rubin R-hat diagnostic.
    
    The input contains multiple chains with a common number of samples. The
    statistic compares between-chain variation with within-chain variation.
    Values near one indicate that the chains have similar means relative to
    their within-chain variability.
    
    Args:
        chains: Finite two-dimensional array with shape
            ``(num_chains, num_samples)``. At least two chains and two samples
            per chain are required.
    
    Returns:
        The classical R-hat statistic as a float. Returns ``1.0`` when both
        between-chain and within-chain variance are zero, and positive infinity
        when within-chain variance is zero but between-chain variance is not.
    
    Raises:
        ValueError: If ``chains`` is not two-dimensional, contains non-finite
            values, or has fewer than two chains or fewer than two samples
            per chain.
    
    Notes:
        This is the classical, unsplit R-hat statistic. It is not the modern
        split-R-hat diagnostic and should not be treated as a complete
        convergence assessment on its own."""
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
