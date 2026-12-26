from statistics import NormalDist
from typing import Callable
from numbers import Integral

import numpy as np

from .estimators import Estimate
from .._backend import dispatch, validate_backend, cpp_function


def _validate_samples(samples, name="samples"):
    if (
        isinstance(samples, bool)
        or not isinstance(samples, Integral)
        or samples < 2
    ):
        raise ValueError(
            f"{name} must be an integer greater than or equal to 2"
        )
    return int(samples)


def _validate_confidence(confidence):
    if (
        isinstance(confidence, bool)
        or not np.isscalar(confidence)
        or not np.isrealobj(confidence)
        or not np.isfinite(confidence)
        or not 0 < confidence < 1
    ):
        raise ValueError("confidence must be between 0 and 1")

    return float(confidence)


def _as_sample_vector(values, samples, name):
    try:
        array = np.asarray(values)

        if (
            not np.issubdtype(array.dtype, np.number)
            or np.iscomplexobj(array)
        ):
            raise ValueError

        array = np.asarray(array, dtype=float)

    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{name} must contain real numeric values"
        ) from None

    if array.ndim != 1 or array.size != samples:
        raise ValueError(
            f"{name} must be a one-dimensional array of length {samples}"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")

    return array


def _summarise(values, confidence):
    confidence = _validate_confidence(confidence)

    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or values.size < 2:
        raise ValueError("at least two observations are required")

    if not np.all(np.isfinite(values)):
        raise ValueError("values must contain only finite values")

    count = values.size
    mean = float(np.mean(values))
    standard_error = float(
        np.std(values, ddof=1) / np.sqrt(count)
    )

    z_score = NormalDist().inv_cdf(
        (1.0 + confidence) / 2.0
    )

    interval = (
        mean - z_score * standard_error,
        mean + z_score * standard_error,
    )

    return Estimate(
        mean,
        standard_error,
        interval,
        count,
    )


def _python_optimal_beta(values, control_values):
    control_variance = float(
        np.var(control_values, ddof=1)
    )

    if control_variance == 0.0:
        return 0.0

    covariance = float(
        np.cov(values, control_values, ddof=1)[0, 1]
    )

    beta = covariance / control_variance

    if not np.isfinite(beta):
        raise FloatingPointError(
            "could not calculate a finite control-variate beta"
        )

    return float(beta)


def _native_function(name):
    function = cpp_function(name)

    if function is None:
        raise NotImplementedError(
            f"The native function '{name}' is unavailable"
        )

    return function


def estimate_antithetic_uniform(
    function: Callable,
    transform: Callable,
    samples: int,
    seed=None,
    confidence: float = 0.95,
    *,
    backend: str = "auto",
):
    """Estimate an expectation using antithetic uniform variates.

        Uniform draws are generated in complementary pairs ``u`` and ``1 - u``.
        The supplied transform maps these uniforms to the input domain, and the
        function is evaluated on both members of each pair. The returned estimate
        is based on the pair averages, so its standard error is calculated across
        pairs rather than individual evaluations.

        Args:
            function: Vectorised callable evaluated on transformed samples. It
                must return one real value per input sample.
            transform: Callable mapping uniform samples in ``[0, 1)`` to the
                desired input domain. It must return one real value per input.
            samples: Total number of function evaluations. Must be an even
                integer of at least two.
            seed (int | None): Optional seed for the random-number generator.
                The native implementation requires an integer seed in the
                unsigned 64-bit range.
            confidence: Confidence level for the normal-approximation interval,
                strictly between zero and one.
            backend: Backend selection: ``"auto"``, ``"python"`` or ``"cpp"``.

        :returns: Estimate of the expectation, with standard error and a
            normal-approximation confidence interval computed from pair averages.
        :rtype: ~montecarlo.simulation.estimators.Estimate

        Raises:
            ValueError: If the sample count is invalid or odd, the confidence
                level is invalid, or generated samples and function outputs have
                invalid shapes or values.
            TypeError: If ``function`` or ``transform`` is not callable.
            NotImplementedError: If the requested native implementation is
                unavailable or cannot accept the supplied seed.
            FloatingPointError: If pair averages contain non-finite values.

        Notes:
            Antithetic variates reduce variance when paired evaluations are
            negatively correlated. They are not guaranteed to improve precision
            for every function and transformation."""
    validate_backend(backend)

    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)

    if samples % 2 != 0:
        raise ValueError("samples must be even")

    if not callable(function) or not callable(transform):
        raise TypeError(
            "function and transform must be callable"
        )

    half_samples = samples // 2

    cpp_seed_supported = (
        isinstance(seed, Integral)
        and not isinstance(seed, bool)
        and 0 <= int(seed) <= 2**64 - 1
    )

    if backend == "cpp" and not cpp_seed_supported:
        raise NotImplementedError(
            "the C++ antithetic sampler requires an integer seed "
            "between 0 and 2**64 - 1"
        )

    def python_samples():
        rng = np.random.default_rng(seed)
        uniforms = rng.random(half_samples)

        return np.column_stack(
            (uniforms, 1.0 - uniforms)
        ).reshape(-1)

    uniforms = dispatch(
        "antithetic_samples",
        backend=backend,
        python_call=python_samples,
        cpp_call=(
            lambda: _native_function("antithetic_samples")(
                half_samples,
                int(seed),
            )
        ) if cpp_seed_supported else None,
    )

    uniforms = _as_sample_vector(
        uniforms,
        samples,
        "antithetic samples",
    )

    paired_uniforms = uniforms.reshape(half_samples, 2)

    first_samples = transform(paired_uniforms[:, 0])
    second_samples = transform(paired_uniforms[:, 1])

    first_samples = _as_sample_vector(
        first_samples,
        half_samples,
        "transform output",
    )
    second_samples = _as_sample_vector(
        second_samples,
        half_samples,
        "transform output",
    )

    first_values = _as_sample_vector(
        function(first_samples),
        half_samples,
        "function output",
    )

    second_values = _as_sample_vector(
        function(second_samples),
        half_samples,
        "function output",
    )

    pair_averages = 0.5 * (
        first_values + second_values
    )

    if not np.all(np.isfinite(pair_averages)):
        raise FloatingPointError(
            "antithetic pair averages contain non-finite values"
        )

    return _summarise(pair_averages, confidence)


def estimate_control_variates(
    function: Callable,
    control: Callable,
    control_mean: float,
    sampler: Callable,
    samples: int,
    pilot_samples=None,
    seed=None,
    confidence: float = 0.95,
    *,
    backend: str = "auto",
):
    """Estimate an expectation using a control variate.

        The function is evaluated alongside a correlated control function whose
        expectation is known. The estimator adjusts each function observation by
        subtracting a scaled deviation of the control observation from its known
        mean. The adjustment coefficient is estimated from the pilot sample when
        ``pilot_samples`` is supplied, or from the main sample otherwise.

        Args:
            function: Vectorised callable whose expectation is being estimated.
                It must return one real value per draw.
            control: Vectorised control callable evaluated on the same draws as
                ``function``.
            control_mean: Known expectation of the control function. Must be a
                finite real scalar.
            sampler: Callable accepting ``(samples, rng)`` and returning draws
                for both functions.
            samples: Number of observations in the main estimation sample. Must
                be an integer of at least two.
            pilot_samples (int | None): Optional number of independent pilot
                observations used to estimate the control coefficient. Must be
                an integer of at least two when provided.
            seed (int | None): Optional seed for the NumPy random-number generator.
            confidence: Confidence level for the normal-approximation interval,
                strictly between zero and one.
            backend: Backend selection for estimating the control coefficient:
                ``"auto"``, ``"python"`` or ``"cpp"``.

        :returns: Control-variate-adjusted estimate, standard error and a
            normal-approximation confidence interval.
        :rtype: ~montecarlo.simulation.estimators.Estimate

        Raises:
            TypeError: If ``function``, ``control`` or ``sampler`` is not callable.
            ValueError: If the sample counts, known control mean, confidence
                level, sampled values or control values are invalid.
            NotImplementedError: If the requested native coefficient estimator
                is unavailable.
            FloatingPointError: If the coefficient or adjusted observations
                cannot be represented as finite values.

        Notes:
            A useful control variate should be correlated with the quantity being
            estimated and have a known expectation. Poorly correlated controls
            may provide little variance reduction. When no pilot sample is used,
            the coefficient is estimated from the same observations used in the
            adjusted estimate."""
    validate_backend(backend)

    if not all(
        callable(item)
        for item in (function, control, sampler)
    ):
        raise TypeError(
            "function, control and sampler must be callable"
        )

    if (
        isinstance(control_mean, bool)
        or not np.isscalar(control_mean)
        or not np.isrealobj(control_mean)
        or not np.isfinite(control_mean)
    ):
        raise ValueError(
            "control_mean must be a finite real number"
        )

    control_mean = float(control_mean)
    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)

    if pilot_samples is not None:
        pilot_samples = _validate_samples(
            pilot_samples,
            "pilot_samples",
        )

    rng = np.random.default_rng(seed)

    beta = None

    def calculate_beta(values, control_values):
        if np.var(control_values, ddof=1) == 0.0:
            return 0.0

        return dispatch(
            "estimate_optimal_control_beta",
            backend=backend,
            python_call=lambda: _python_optimal_beta(
                values,
                control_values,
            ),
            cpp_call=lambda: _native_function(
                "estimate_optimal_control_beta"
            )(
                values.tolist(),
                control_values.tolist(),
            ),
        )

    if pilot_samples is not None:
        pilot_draws = sampler(pilot_samples, rng)

        pilot_values = _as_sample_vector(
            function(pilot_draws),
            pilot_samples,
            "pilot function values",
        )

        pilot_controls = _as_sample_vector(
            control(pilot_draws),
            pilot_samples,
            "pilot control values",
        )

        beta = calculate_beta(
            pilot_values,
            pilot_controls,
        )

    draws = sampler(samples, rng)

    values = _as_sample_vector(
        function(draws),
        samples,
        "function values",
    )

    control_values = _as_sample_vector(
        control(draws),
        samples,
        "control values",
    )

    if beta is None:
        beta = calculate_beta(
            values,
            control_values,
        )

    with np.errstate(over="ignore", invalid="ignore"):
        adjusted_values = (
            values - beta * (control_values - control_mean)
        )

    if not np.all(np.isfinite(adjusted_values)):
        raise FloatingPointError(
            "control-variate adjustment produced non-finite values"
        )

    return _summarise(
        adjusted_values,
        confidence,
    )


def estimate_importance_sampling(
    function: Callable,
    target_pdf: Callable,
    proposal_pdf: Callable,
    sampler: Callable,
    samples: int,
    seed=None,
    confidence: float = 0.95,
    *,
    backend: str = "auto",
):
    """Estimate an expectation using importance sampling.

        Samples are drawn from a proposal distribution, then weighted by the
        ratio of the target density to the proposal density. The supplied
        ``sampler`` must generate draws from the proposal distribution, and the
        density callables must evaluate the corresponding densities at those
        draws.

        Args:
            function: Vectorised callable whose target expectation is being
                estimated. It must return one real value per draw.
            target_pdf: Callable evaluating the target probability density at
                the supplied draws.
            proposal_pdf: Callable evaluating the proposal probability density
                at the supplied draws.
            sampler: Callable accepting ``(samples, rng)`` and drawing from the
                proposal distribution.
            samples: Number of proposal draws. Must be an integer of at least
                two.
            seed (int | None): Optional seed for the NumPy random-number generator.
            confidence: Confidence level for the normal-approximation interval,
                strictly between zero and one.
            backend: Backend selection for importance-weight calculation:
                ``"auto"``, ``"python"`` or ``"cpp"``.

        :returns: Weighted estimate, standard error and a normal-approximation
            confidence interval.
        :rtype: ~montecarlo.simulation.estimators.Estimate

        Raises:
            TypeError: If any supplied function or sampler is not callable.
            ValueError: If the sample count or confidence level is invalid,
                density values are negative, output arrays have invalid shapes
                or values, or the proposal density is zero where the target
                density is positive.
            NotImplementedError: If the requested native weight calculation is
                unavailable.
            FloatingPointError: If importance weights or weighted observations
                contain non-finite values.

        Notes:
            The proposal distribution must cover the support of the target
            wherever the integrand contributes. Large or highly variable weights
            can make the estimator unstable. The returned uncertainty estimate
            is based on the observed weighted values and a normal approximation;
            it does not guarantee reliable coverage for heavy-tailed weights."""
    validate_backend(backend)

    if not all(
        callable(item)
        for item in (
            function,
            target_pdf,
            proposal_pdf,
            sampler,
        )
    ):
        raise TypeError(
            "function, target_pdf, proposal_pdf and sampler "
            "must be callable"
        )

    samples = _validate_samples(samples)
    confidence = _validate_confidence(confidence)

    rng = np.random.default_rng(seed)
    draws = sampler(samples, rng)

    values = _as_sample_vector(
        function(draws),
        samples,
        "function values",
    )

    target_densities = _as_sample_vector(
        target_pdf(draws),
        samples,
        "target densities",
    )

    proposal_densities = _as_sample_vector(
        proposal_pdf(draws),
        samples,
        "proposal densities",
    )

    if np.any(target_densities < 0):
        raise ValueError(
            "target densities must be non-negative"
        )

    if np.any(proposal_densities < 0):
        raise ValueError(
            "proposal densities must be non-negative"
        )

    unsupported = (
        (proposal_densities == 0)
        & (target_densities > 0)
    )

    if np.any(unsupported):
        raise ValueError(
            "Proposal density is zero where target density is positive"
        )

    both_zero = (
        (target_densities == 0)
        & (proposal_densities == 0)
    )

    safe_target = target_densities.copy()
    safe_proposal = proposal_densities.copy()

    safe_target[both_zero] = 0.0
    safe_proposal[both_zero] = 1.0

    try:
        weights = dispatch(
            "calculate_importance_weights",
            backend=backend,
            python_call=lambda: np.divide(
                target_densities,
                proposal_densities,
                out=np.zeros_like(target_densities),
                where=proposal_densities > 0,
            ),
            cpp_call=lambda: _native_function(
                "calculate_importance_weights"
            )(
                safe_target.tolist(),
                safe_proposal.tolist(),
            ),
        )
    except OverflowError as error:
        raise FloatingPointError(
            "Importance weights contain non-finite values"
        ) from error

    weights = np.asarray(weights, dtype=float)

    if weights.ndim != 1 or weights.size != samples:
        raise ValueError(
            "importance weights must be a one-dimensional "
            f"array of length {samples}"
        )

    if not np.all(np.isfinite(weights)):
        raise FloatingPointError(
            "Importance weights contain non-finite values"
        )

    if np.any(weights < 0):
        raise ValueError(
            "importance weights must be non-negative"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        weighted_values = values * weights

    if not np.all(np.isfinite(weighted_values)):
        raise FloatingPointError(
            "Weighted observations contain non-finite values"
        )

    return _summarise(
        weighted_values,
        confidence,
    )
