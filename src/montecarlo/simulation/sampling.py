from collections.abc import Callable, Sequence
from math import prod
from numbers import Integral

import numpy as np

from .. import _backend


RNG = np.random.Generator
Array = np.ndarray


def _get_rng(rng: RNG | None) -> RNG:
    """Return a supplied generator or create a new one."""
    if rng is None:
        return np.random.default_rng()

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator or None")

    return rng


def _validate_count(value: int, name: str, minimum: int = 0) -> int:
    """Validate an integer sample count."""
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")

    value = int(value)

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")

    return value


def _validate_native_samples(values, size):
    result = np.asarray(values, dtype=float).reshape(size)

    if not np.all(np.isfinite(result)):
        raise ValueError("Native sampling returned non-finite values.")

    return result


def _get_total_samples(size: int | tuple[int, ...]) -> int:
    """Calculate the total number of elements in a requested sample shape."""
    if isinstance(size, Integral) and not isinstance(size, (bool, np.bool_)):
        if size < 0:
            raise ValueError("size must be non-negative")
        return int(size)

    if not isinstance(size, tuple):
        raise TypeError("size must be an integer or a tuple of integers")

    for dim in size:
        if not isinstance(dim, Integral) or isinstance(dim, (bool, np.bool_)):
            raise TypeError("size dimensions must be integers")
        if dim < 0:
            raise ValueError("size dimensions must be non-negative")

    return prod(size)


def _as_real_array(value, name: str) -> Array:
    """Convert input to a finite real-valued NumPy array."""
    array = np.asarray(value)

    if np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real values")

    try:
        array = array.astype(float)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must contain numeric values") from None

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")

    return array


def _scalar_density(function: Callable, value, name: str) -> float:
    """Evaluate a probability density and validate its scalar result."""
    result = np.asarray(function(value))

    if result.ndim != 0 or np.iscomplexobj(result):
        raise ValueError(f"{name} must return a real scalar")

    try:
        result = float(result)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must return a real scalar") from None

    if not np.isfinite(result) or result < 0:
        raise ValueError(f"{name} must return a finite non-negative value")

    return result


def box_muller(
    size: int | tuple[int, ...],
    rng: RNG | None = None,
    backend: str = "auto",
) -> Array:
    """Generate standard-normal samples using the Box–Muller transform.
    
    The requested output shape may be an integer or a tuple of dimensions.
    When a generator is supplied, it is advanced to produce the samples.
    
    Parameters
    ----------
    size : int or tuple of int
        Number of samples or requested output shape. Dimensions must be
        non-negative.
    rng : numpy.random.Generator or None, optional
        Random-number generator. A new generator is created when omitted.
    backend : {"auto", "python", "cpp"}, optional
        Backend selection. The native backend uses a seed drawn from ``rng``;
        its random stream is not identical to the Python implementation.
    
    Returns
    -------
    numpy.ndarray
        Standard-normal samples with the requested shape.
    
    Raises
    ------
    TypeError
        If the size or random-number generator has an invalid type.
    ValueError
        If a size dimension is negative or native output is invalid.
    RuntimeError
        If the requested backend cannot be used.
    """
    _backend.validate_backend(backend)
    generator = _get_rng(rng)
    total = _get_total_samples(size)
    return np.asarray(_backend.dispatch(
        "normal_samples",
        backend=backend,
        python_call=lambda: _box_muller_values(total, generator).reshape(size),
        cpp_call=lambda: _validate_native_samples(
            _backend.cpp_function("normal_samples")(
                total,
                0.0,
                1.0,
                int(generator.integers(
                    0,
                    np.iinfo(np.uint64).max,
                    dtype=np.uint64
                )),
            ),
            size,
        ),
    ), dtype=float)


def _box_muller_values(total_samples: int, rng: RNG) -> Array:
    pairs = (total_samples + 1) // 2
    u1 = rng.random(pairs)
    u2 = rng.random(pairs)

    u1 = np.maximum(u1, np.finfo(float).tiny)

    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * np.pi * u2

    values = np.empty(2 * pairs, dtype=float)
    values[0::2] = radius * np.cos(angle)
    values[1::2] = radius * np.sin(angle)

    return values[:total_samples]


def normal(
    size: int | tuple[int, ...],
    rng: RNG | None = None,
    backend: str = "auto",
) -> Array:
    """Generate standard-normal samples using the Box–Muller transform.
    
    This is a convenience wrapper around :func:`box_muller` and has the
    same shape, random-number generator and backend behaviour.
    
    Parameters
    ----------
    size : int or tuple of int
        Number of samples or requested output shape.
    rng : numpy.random.Generator or None, optional
        Random-number generator; a new generator is created when omitted.
    backend : {"auto", "python", "cpp"}, optional
        Backend selection.
    
    Returns
    -------
    numpy.ndarray
        Standard-normal samples with the requested shape.
    
    Raises
    ------
    TypeError
        If ``size`` or ``rng`` has an invalid type.
    ValueError
        If a size dimension is negative or native output is invalid.
    RuntimeError
        If the requested backend cannot be used.
    """
    return box_muller(size, rng=rng, backend=backend)


def uniform(
    low: float = 0.0,
    high: float = 1.0,
    size: int | tuple[int, ...] | None = None,
    rng: RNG | None = None,
    backend: str = "auto",
) -> Array:
    """Generate samples from a continuous uniform distribution.
    
    Samples are drawn from the half-open interval ``[low, high)``. If
    ``size`` is omitted, a single scalar sample is returned; otherwise the
    requested array shape is used.
    
    Parameters
    ----------
    low : float, optional
        Inclusive lower bound. Must be finite.
    high : float, optional
        Exclusive upper bound. Must be finite and greater than ``low``.
    size : int, tuple of int, or None, optional
        Output shape. Dimensions must be non-negative.
    rng : numpy.random.Generator or None, optional
        Random-number generator; a new generator is created when omitted.
    backend : {"auto", "python", "cpp"}, optional
        Backend selection. Native sampling is used for sized outputs when
        a compatible adapter is available.
    
    Returns
    -------
    numpy.ndarray or float
        Uniformly distributed sample or array of samples.
    
    Raises
    ------
    TypeError
        If bounds, size or ``rng`` have invalid types.
    ValueError
        If bounds are non-finite or not strictly increasing, or a size
        dimension is negative.
    RuntimeError
        If the requested backend cannot be used.
    """
    _backend.validate_backend(backend)
    if isinstance(low, (bool, np.bool_)) or isinstance(high, (bool, np.bool_)):
        raise TypeError("low and high must be real numbers")

    try:
        low = float(low)
        high = float(high)
    except (TypeError, ValueError):
        raise TypeError("low and high must be real numbers") from None

    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Bounds must be finite")

    if low >= high:
        raise ValueError("low must be strictly less than high")


    if size is not None:
        total = _get_total_samples(size)
        generator = _get_rng(rng)

        result = _backend.dispatch(
            "uniform_samples",
            backend=backend,
            python_call=lambda: generator.uniform(low, high, size=size),
            cpp_call=lambda: _validate_native_samples(
                _backend.cpp_function("uniform_samples")(
                    total,
                    low,
                    high,
                    int(generator.integers(
                        0,
                        np.iinfo(np.uint64).max,
                        dtype=np.uint64
                    )),
                ),
                size,
            ),
        )

        return np.asarray(result, dtype=float)

    if backend == "cpp":
        return _backend.dispatch(
            "uniform_samples",
            backend=backend,
            python_call=lambda: _get_rng(rng).uniform(
                low, high, size=size
            ),
        )

    return _get_rng(rng).uniform(low, high, size=size)



def exponential(
    scale: float = 1.0,
    size: int | tuple[int, ...] | None = None,
    rng: RNG | None = None,
    backend: str = "auto",
) -> Array:
    """Generate samples from an exponential distribution.
    
    The implementation uses inverse-transform sampling. ``scale`` is the
    distribution's mean and must be finite and strictly positive.
    
    Parameters
    ----------
    scale : float, optional
        Positive scale parameter.
    size : int, tuple of int, or None, optional
        Output shape. If omitted, one scalar sample is generated. The native
        backend requires a sized output.
    rng : numpy.random.Generator or None, optional
        Random-number generator; a new generator is created when omitted.
    backend : {"auto", "python", "cpp"}, optional
        Backend selection.
    
    Returns
    -------
    numpy.ndarray or float
        Exponential sample or array of samples.
    
    Raises
    ------
    TypeError
        If ``scale``, ``size`` or ``rng`` has an invalid type.
    ValueError
        If ``scale`` is non-finite or not strictly positive, or a size
        dimension is negative.
    NotImplementedError
        If the C++ backend is explicitly requested without a sized output.
    RuntimeError
        If the requested backend cannot be used.
    """
    _backend.validate_backend(backend)
    if isinstance(scale, (bool, np.bool_)) or not np.isscalar(scale):
        raise TypeError("scale must be a real number")

    try:
        scale = float(scale)
    except (TypeError, ValueError):
        raise TypeError("scale must be a real number") from None

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and strictly positive")

    generator = _get_rng(rng)
    if size is None:
        if backend == "cpp":
            raise NotImplementedError("'exponential_samples' requires a sized output for the C++ adapter.")
        u = generator.random(size=None)
        return -scale * np.log1p(-u)

    total = _get_total_samples(size)
    return _backend.dispatch(
        "exponential_samples",
        backend=backend,
        python_call=lambda: -scale * np.log1p(
            -generator.random(size=size)
        ),
        cpp_call=lambda: _validate_native_samples(
            _backend.cpp_function("exponential_samples")(
                total,
                1.0 / scale,
                int(generator.integers(
                    0,
                    np.iinfo(np.uint64).max,
                    dtype=np.uint64
                )),
            ),
            size,
        ),
    )

def inverse_transform(
    u: Array,
    inverse_cdf: Callable[[Array], Array],
) -> Array:
    """Apply inverse-transform sampling to uniform variates.
    
    The supplied inverse CDF is evaluated on ``u``. It must return real
    numeric values with exactly the same shape as the input. Values at the
    endpoints are passed through unchanged, so the callback must define
    appropriate endpoint behaviour.
    
    Parameters
    ----------
    u : array_like
        Uniform variates in the closed interval ``[0, 1]``.
    inverse_cdf : callable
        Function accepting a NumPy array of uniform variates and returning
        transformed values with the same shape.
    
    Returns
    -------
    numpy.ndarray
        Transformed samples.
    
    Raises
    ------
    TypeError
        If ``inverse_cdf`` is not callable or the input is non-numeric.
    ValueError
        If inputs lie outside ``[0, 1]``, are non-finite or complex, or the
        callback returns complex, non-numeric, NaN or incorrectly shaped data.
    """
    if not callable(inverse_cdf):
        raise TypeError("inverse_cdf must be callable")

    values = _as_real_array(u, "u")

    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Inverse transform inputs must be in [0, 1]")

    result = np.asarray(inverse_cdf(values))

    if np.iscomplexobj(result):
        raise ValueError("inverse_cdf must return real values")

    try:
        result = result.astype(float)
    except (TypeError, ValueError):
        raise ValueError("inverse_cdf must return numeric values") from None

    if result.shape != values.shape:
        raise ValueError("inverse_cdf must preserve the input shape")

    if np.any(np.isnan(result)):
        raise ValueError("inverse_cdf must not return NaN values")

    return result


def rejection_sampling(
    target_pdf: Callable,
    proposal_sampler: Callable,
    proposal_pdf: Callable,
    envelope: float,
    size: int,
    rng: RNG | None = None,
    max_iterations: int = 1_000_000,
) -> Array:
    """Generate samples using rejection sampling.
    
    Proposals are drawn in batches from ``proposal_sampler`` and accepted
    with probability ``target_pdf(x) / (envelope * proposal_pdf(x))``.
    The envelope must be a valid global upper bound on the target-to-proposal
    density ratio over the target support.
    
    The proposal sampler must accept ``(size, rng)`` and return an array
    whose first dimension equals the requested number of proposals. The
    density callbacks must each return a finite, non-negative real scalar
    for every proposed value.
    
    Parameters
    ----------
    target_pdf : callable
        Target density evaluated at one proposed value at a time.
    proposal_sampler : callable
        Function accepting ``(size, rng)`` and returning a batch of proposals.
    proposal_pdf : callable
        Proposal density evaluated at one proposed value at a time.
    envelope : float
        Positive finite envelope constant satisfying
        ``target_pdf(x) <= envelope * proposal_pdf(x)`` throughout the
        target support.
    size : int
        Number of accepted samples to generate. May be zero.
    rng : numpy.random.Generator or None, optional
        Random-number generator; a new generator is created when omitted.
    max_iterations : int, optional
        Maximum number of proposals to process before giving up.
    
    Returns
    -------
    numpy.ndarray
        Accepted samples. The leading dimension is ``size``; trailing
        dimensions are determined by the proposal sampler.
    
    Raises
    ------
    TypeError
        If callbacks, counts, envelope or ``rng`` have invalid types.
    ValueError
        If the envelope is invalid, proposal shapes are inconsistent, a
        density is invalid, the envelope is too small, or the proposal
        density is zero where the target density is positive.
    RuntimeError
        If the iteration limit is reached before enough samples are accepted.
    """
    if not callable(target_pdf) or not callable(proposal_sampler) or not callable(proposal_pdf):
        raise TypeError("Density and sampler arguments must be callable")

    size = _validate_count(size, "size")
    max_iterations = _validate_count(max_iterations, "max_iterations", minimum=1)

    if isinstance(envelope, (bool, np.bool_)):
        raise TypeError("envelope must be a positive real number")

    try:
        envelope = float(envelope)
    except (TypeError, ValueError):
        raise TypeError("envelope must be a positive real number") from None

    if not np.isfinite(envelope) or envelope <= 0:
        raise ValueError("envelope must be finite and strictly positive")

    rng = _get_rng(rng)

    if size == 0:
        return np.empty(0, dtype=float)

    accepted = []
    iterations = 0
    output_shape = None

    while len(accepted) < size and iterations < max_iterations:
        remaining = size - len(accepted)
        proposals = np.asarray(proposal_sampler(remaining, rng))

        if proposals.ndim == 0 or proposals.shape[0] != remaining:
            raise ValueError(
                "proposal_sampler must return one proposal per requested sample"
            )

        if np.iscomplexobj(proposals):
            raise ValueError("proposals must be real-valued")

        if output_shape is None:
            output_shape = proposals.shape[1:]
        elif proposals.shape[1:] != output_shape:
            raise ValueError("proposal_sampler returned inconsistent shapes")

        for proposal in proposals:
            proposal = np.asarray(proposal)
            target_value = _scalar_density(target_pdf, proposal, "target_pdf")
            proposal_value = _scalar_density(proposal_pdf, proposal, "proposal_pdf")

            if proposal_value == 0:
                if target_value > 0:
                    raise ValueError(
                        "proposal density is zero where target density is positive"
                    )
                continue

            ratio = target_value / (envelope * proposal_value)

            if ratio > 1.0 + 1e-12:
                raise ValueError(
                    "envelope is too small: target_pdf exceeds envelope * proposal_pdf"
                )

            if rng.random() < min(ratio, 1.0):
                accepted.append(proposal.copy())

                if len(accepted) == size:
                    break

        iterations += remaining

    if len(accepted) < size:
        raise RuntimeError(
            "Rejection sampling did not produce enough samples. "
            "Check the envelope and proposal distribution."
        )

    return np.asarray(accepted).reshape((size,) + output_shape)


def metropolis_hastings(
    log_target: Callable,
    proposal_sampler: Callable,
    initial_state,
    n_samples: int,
    burn_in: int = 0,
    thin: int = 1,
    rng: RNG | None = None,
    proposal_log_prob: Callable | None = None,
) -> Array:
    """Generate Markov chain samples using Metropolis–Hastings.
    
    At each iteration, ``proposal_sampler`` proposes a state from the
    current state. The proposal is accepted according to the target
    log-density and, for asymmetric proposals, the Hastings correction.
    If ``proposal_log_prob`` is omitted, the proposal is treated as
    symmetric.
    
    The proposal sampler must accept ``(current_state, rng)``. The optional
    proposal log-probability callback must accept
    ``(new_state, old_state)`` and return the log proposal probability.
    
    Parameters
    ----------
    log_target : callable
        Unnormalised target log-density, accepting a state array and
        returning a real scalar.
    proposal_sampler : callable
        Function accepting ``(current_state, rng)`` and returning a proposed
        state with the same shape as the initial state.
    initial_state : array_like
        Non-empty initial state.
    n_samples : int
        Number of states to retain after burn-in and thinning.
    burn_in : int, optional
        Number of initial iterations to discard.
    thin : int, optional
        Number of iterations between retained states; must be at least one.
    rng : numpy.random.Generator or None, optional
        Random-number generator; a new generator is created when omitted.
    proposal_log_prob : callable or None, optional
        Log proposal probability callback for asymmetric proposals, called
        in both directions.
    
    Returns
    -------
    numpy.ndarray
        Retained chain with shape ``(n_samples,) + initial_state.shape``.
    
    Raises
    ------
    TypeError
        If callbacks, counts or ``rng`` have invalid types.
    ValueError
        If the initial or proposed state is invalid, state shapes differ,
        or a log-probability callback returns an invalid value.
    """
    if not callable(log_target) or not callable(proposal_sampler):
        raise TypeError("log_target and proposal_sampler must be callable")

    if proposal_log_prob is not None and not callable(proposal_log_prob):
        raise TypeError("proposal_log_prob must be callable or None")

    n_samples = _validate_count(n_samples, "n_samples")
    burn_in = _validate_count(burn_in, "burn_in")
    thin = _validate_count(thin, "thin", minimum=1)

    current = _as_real_array(initial_state, "initial_state")

    if current.size == 0:
        raise ValueError("initial_state must not be empty")

    rng = _get_rng(rng)
    current_log_prob = float(log_target(current))

    if np.isnan(current_log_prob) or current_log_prob == np.inf:
        raise ValueError("log_target must return a valid log probability")

    total_iterations = burn_in + n_samples * thin
    retained = []

    for iteration in range(total_iterations):
        proposed = _as_real_array(
            proposal_sampler(current.copy(), rng),
            "proposed state",
        )

        if proposed.shape != current.shape:
            raise ValueError("proposed states must match the initial state shape")

        proposed_log_prob = float(log_target(proposed))

        if np.isnan(proposed_log_prob) or proposed_log_prob == np.inf:
            raise ValueError("log_target returned an invalid log probability")

        log_acceptance = proposed_log_prob - current_log_prob

        if proposal_log_prob is not None:
            forward = float(proposal_log_prob(proposed, current))
            reverse = float(proposal_log_prob(current, proposed))

            if np.isnan(forward) or np.isnan(reverse):
                raise ValueError("proposal_log_prob returned NaN")

            log_acceptance += reverse - forward

        if np.log(rng.random()) < min(0.0, log_acceptance):
            current = proposed
            current_log_prob = proposed_log_prob

        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            retained.append(current.copy())

    return np.asarray(retained).reshape((n_samples,) + current.shape)


def gibbs_sampling(
    conditional_samplers: Sequence[Callable],
    initial_state,
    n_samples: int,
    burn_in: int = 0,
    thin: int = 1,
    rng: RNG | None = None,
) -> Array:
    """Generate samples using Gibbs sampling.
    
    Each iteration updates coordinates in order, using the corresponding
    conditional sampler. Every conditional sampler receives a copy of the
    current state and the shared random-number generator, and must return
    one finite real scalar for its coordinate.
    
    Parameters
    ----------
    conditional_samplers : sequence of callable
        One conditional sampler per state coordinate. Each callback accepts
        ``(current_state, rng)`` and returns a scalar.
    initial_state : array_like
        One-dimensional initial state whose length matches the number of
        conditional samplers.
    n_samples : int
        Number of states to retain after burn-in and thinning.
    burn_in : int, optional
        Number of initial iterations to discard.
    thin : int, optional
        Number of iterations between retained states; must be at least one.
    rng : numpy.random.Generator or None, optional
        Random-number generator; a new generator is created when omitted.
    
    Returns
    -------
    numpy.ndarray
        Retained states with shape ``(n_samples, state_dimension)``.
    
    Raises
    ------
    TypeError
        If the conditional samplers are not a sequence of callables or
        counts or ``rng`` have invalid types.
    ValueError
        If no samplers are supplied, the initial state has the wrong shape,
        or a conditional sampler returns a non-scalar, non-real or
        non-finite value.
    """
    if not isinstance(conditional_samplers, Sequence) or isinstance(
        conditional_samplers, (str, bytes)
    ):
        raise TypeError("conditional_samplers must be a sequence of callables")

    if len(conditional_samplers) == 0:
        raise ValueError("At least one conditional sampler is required")

    if not all(callable(sampler) for sampler in conditional_samplers):
        raise TypeError("Every conditional sampler must be callable")

    n_samples = _validate_count(n_samples, "n_samples")
    burn_in = _validate_count(burn_in, "burn_in")
    thin = _validate_count(thin, "thin", minimum=1)

    state = _as_real_array(initial_state, "initial_state").copy()

    if state.ndim != 1 or state.size != len(conditional_samplers):
        raise ValueError(
            "initial_state must be one-dimensional and match the number "
            "of conditional samplers"
        )

    rng = _get_rng(rng)
    retained = []
    total_iterations = burn_in + n_samples * thin

    for iteration in range(total_iterations):
        for index, sampler in enumerate(conditional_samplers):
            value = np.asarray(sampler(state.copy(), rng))

            if value.ndim != 0 or np.iscomplexobj(value):
                raise ValueError("Each conditional sampler must return a real scalar")

            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    "Each conditional sampler must return a real scalar"
                ) from None

            if not np.isfinite(value):
                raise ValueError("Conditional samplers must return finite values")

            state[index] = value

        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            retained.append(state.copy())

    return np.asarray(retained).reshape((n_samples, state.size))


def multivariate_normal(
    mean: Array,
    covariance: Array,
    size: int = 1,
    rng: RNG | None = None,
) -> Array:
    """Generate samples from a multivariate normal distribution.
    
    Sampling uses NumPy's multivariate-normal generator. The covariance
    matrix must be symmetric and positive definite; positive-semidefinite
    matrices are not accepted by the Cholesky validation.
    
    Parameters
    ----------
    mean : array_like
        Non-empty one-dimensional mean vector.
    covariance : array_like
        Symmetric positive-definite covariance matrix with shape
        ``(dimension, dimension)``.
    size : int, optional
        Number of samples to generate. May be zero.
    rng : numpy.random.Generator or None, optional
        Random-number generator; a new generator is created when omitted.
    
    Returns
    -------
    numpy.ndarray
        Samples with shape ``(size, dimension)``.
    
    Raises
    ------
    TypeError
        If inputs are non-numeric or ``size`` or ``rng`` has an invalid type.
    ValueError
        If inputs contain non-finite or complex values, the mean or
        covariance has an invalid shape, the covariance is not symmetric
        positive definite, or ``size`` is negative.
    """
    mean = _as_real_array(mean, "mean")
    covariance = _as_real_array(covariance, "covariance")

    if mean.ndim != 1 or mean.size == 0:
        raise ValueError("mean must be a non-empty one-dimensional array")

    if covariance.shape != (mean.size, mean.size):
        raise ValueError("covariance must be a square matrix matching mean")

    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric")

    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        raise ValueError("covariance must be positive definite") from None

    size = _validate_count(size, "size")

    return _get_rng(rng).multivariate_normal(mean, covariance, size=size)
