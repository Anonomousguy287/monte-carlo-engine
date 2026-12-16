
"""Sampling algorithms implemented by this project."""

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
    """Generate standard-normal samples with the Box–Muller transform."""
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
    """Generate standard-normal samples using Box–Muller."""
    return box_muller(size, rng=rng, backend=backend)


def uniform(
    low: float = 0.0,
    high: float = 1.0,
    size: int | tuple[int, ...] | None = None,
    rng: RNG | None = None,
    backend: str = "auto",
) -> Array:
    """Generate uniform samples over [low, high)."""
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
    """Generate exponential samples using inverse transform sampling."""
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
    """Transform uniform samples using a supplied inverse CDF."""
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

    proposal_sampler must accept (size, rng) and return an array
    whose first dimension is the requested number of proposals.

    envelope must satisfy:
        target_pdf(x) <= envelope * proposal_pdf(x)

    for every point in the target distribution's support.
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
    """Generate samples using the Metropolis–Hastings algorithm.

    proposal_sampler(current_state, rng) generates a proposed state.

    For asymmetric proposals, provide proposal_log_prob(new_state, old_state).
    If omitted, the proposal is assumed to be symmetric.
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

    Each conditional sampler must accept (current_state, rng)
    and return a scalar value for the coordinate it updates.

    The conditional samplers are called in coordinate order.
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
    """Generate samples from a multivariate normal distribution."""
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
