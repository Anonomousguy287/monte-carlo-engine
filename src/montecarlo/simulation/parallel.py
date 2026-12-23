import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from numbers import Integral, Real
from statistics import NormalDist
from typing import Any, Callable

import numpy as np

from .._backend import dispatch, cpp_function
from .estimators import Estimate, Sampler, estimate_mean


def _validate_integer(value: Any, name: str, minimum: int = 1) -> int:
    """Validate an integer argument, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")

    value = int(value)

    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")

    return value


def _validate_seed(seed: int | None) -> int | None:
    """Validate an optional non-negative random seed."""
    if seed is None:
        return None

    return _validate_integer(seed, "seed", minimum=0)


def _validate_confidence(confidence: float) -> float:
    """Validate a confidence level."""
    if (
        not np.isscalar(confidence)
        or isinstance(confidence, (bool, np.bool_))
        or np.iscomplexobj(confidence)
    ):
        raise ValueError("confidence must be a finite real scalar")

    confidence = float(confidence)

    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")

    return confidence


def _validate_finite_real(value: Any, name: str) -> float:
    """Validate a finite real scalar."""
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number")

    return float(value)


def _resolve_seed(seed: int | None) -> int:
    """Resolve None to a valid unsigned 64-bit seed."""
    if seed is not None:
        return seed

    sequence = np.random.SeedSequence()
    return int(sequence.generate_state(1, dtype=np.uint64)[0])

def _validate_native_samples(values, count, function_name):
    """Validate samples returned by a native parallel function."""
    result = np.asarray(values, dtype=float)

    if result.shape != (count,):
        raise ValueError(
            f"Native {function_name} returned an unexpected output shape."
        )

    if not np.all(np.isfinite(result)):
        raise ValueError(
            f"Native {function_name} returned non-finite values."
        )

    return result

def _calculate_interval(
    value: float,
    standard_error: float,
    confidence: float,
) -> tuple[float, float]:
    """Calculate a normal-approximation confidence interval."""
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)

    return (
        value - z * standard_error,
        value + z * standard_error,
    )


def spawn_generators(
    streams: int,
    seed: int | None = None,
) -> list[np.random.Generator]:
    """Create independent NumPy random-number generators.

A parent ``SeedSequence`` spawns one child sequence per requested stream.
Each child sequence is used to initialise a separate ``numpy.random.Generator``.
Providing the same seed and stream count reproduces the same collection of
generator streams.

Args:
    streams: Number of generators to create. Must be a positive integer.
    seed: Optional non-negative integer seed. If ``None``, NumPy obtains
        entropy for the parent seed sequence.

Returns:
    list[numpy.random.Generator]: Independent generators, one per stream.

Raises:
    TypeError: If ``streams`` or a supplied ``seed`` is not an integer.
    ValueError: If ``streams`` is less than one or ``seed`` is negative."""
    streams = _validate_integer(streams, "streams")
    seed = _validate_seed(seed)

    seed_sequence = np.random.SeedSequence(seed)
    child_sequences = seed_sequence.spawn(streams)

    return [
        np.random.default_rng(child_sequence)
        for child_sequence in child_sequences
    ]


def _spawn_seeds(count: int, seed: int | None) -> list[int]:
    """Generate independent integer seeds for execution tasks."""
    generators = spawn_generators(count, seed)

    return [
        int(generator.integers(
            0, np.iinfo(np.uint64).max, dtype=np.uint64
        ))
        for generator in generators
    ]


def _partition_samples(total_samples: int, workers: int) -> list[int]:
    """Split a sample count as evenly as possible."""
    base = total_samples // workers
    remainder = total_samples % workers

    return [
        base + (1 if index < remainder else 0)
        for index in range(workers)
    ]


def _run_batch(
    function: Callable[[int, np.random.Generator], Any],
    samples: int,
    seed: int,
) -> Any:
    """Execute one batch using its own random-number generator."""
    rng = np.random.default_rng(seed)
    return function(samples, rng)


def batch_simulation(
    function: Callable[[int, np.random.Generator], Any],
    total_samples: int,
    batch_size: int,
    workers: int | None = None,
    backend: str = "serial",
    seed: int | None = None,
) -> list[Any]:
    """Run a simulation callback over independently seeded batches.

The callback must accept ``function(batch_samples, rng)``, where ``rng`` is
a NumPy random-number generator. Each batch receives its own generator,
derived from the parent seed sequence. Results are returned in batch order.

The final batch may contain fewer samples than ``batch_size``. Serial,
thread and process execution use the same batch partition and derived
batch seeds, although callback behaviour and external state can still
affect reproducibility.

Args:
    function: Callable receiving the batch sample count and its generator.
    total_samples: Total number of samples to process. Must be positive.
    batch_size: Maximum number of samples in each batch. Must be positive.
    workers: Maximum number of worker threads or processes. If ``None``,
        the available CPU count is used for parallel execution.
    backend: Execution mode: ``"serial"``, ``"thread"`` or ``"process"``.
    seed: Optional non-negative seed used to derive independent batch seeds.

Returns:
    list[Any]: One callback result per batch, in submission order.

Raises:
    TypeError: If integer arguments are not integers or ``function`` is
        not callable.
    ValueError: If sample counts, batch size, workers, seed or backend
        are invalid.
    Exception: Exceptions raised by the callback are propagated from
        the corresponding future in parallel execution.

Notes:
    Process execution requires the callback and its arguments to be
    serialisable by the multiprocessing environment."""
    total_samples = _validate_integer(
        total_samples, "total_samples", minimum=1
    )
    batch_size = _validate_integer(batch_size, "batch_size")
    seed = _validate_seed(seed)

    if not callable(function):
        raise TypeError("function must be callable")

    if backend not in {"serial", "thread", "process"}:
        raise ValueError(
            "backend must be 'serial', 'thread', or 'process'"
        )

    batch_sizes = [
        min(batch_size, total_samples - start)
        for start in range(0, total_samples, batch_size)
    ]

    seeds = _spawn_seeds(len(batch_sizes), seed)

    if backend == "serial":
        return [
            _run_batch(function, size, task_seed)
            for size, task_seed in zip(batch_sizes, seeds)
        ]

    if workers is None:
        workers = os.cpu_count() or 1

    workers = _validate_integer(workers, "workers")
    workers = min(workers, len(batch_sizes))

    executor_class = (
        ThreadPoolExecutor if backend == "thread"
        else ProcessPoolExecutor
    )

    with executor_class(max_workers=workers) as executor:
        futures = [
            executor.submit(_run_batch, function, size, task_seed)
            for size, task_seed in zip(batch_sizes, seeds)
        ]

        return [future.result() for future in futures]


def _worker_estimate(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int,
    confidence: float,
) -> Estimate:
    """Run a Monte Carlo mean estimation task in one worker."""
    return estimate_mean(
        function=function,
        sampler=sampler,
        samples=samples,
        seed=seed,
        confidence=confidence,
    )


def _combine_estimates(
    results: list[Estimate],
    confidence: float,
) -> Estimate:
    """Combine independent estimates using pooled sample variance."""
    if not results:
        raise ValueError("results must not be empty")

    total_samples = sum(result.samples for result in results)

    if total_samples < 2:
        raise ValueError("at least two total samples are required")

    combined_value = sum(
        result.value * result.samples for result in results
    ) / total_samples

    within_group_ss = sum(
        (result.samples - 1)
        * result.standard_error**2
        * result.samples
        for result in results
    )

    between_group_ss = sum(
        result.samples * (result.value - combined_value) ** 2
        for result in results
    )

    pooled_variance = (
        within_group_ss + between_group_ss
    ) / (total_samples - 1)

    if not np.isfinite(pooled_variance) or pooled_variance < 0.0:
        raise FloatingPointError("Pooled sample variance is invalid")

    combined_se = float(np.sqrt(pooled_variance / total_samples))

    interval = _calculate_interval(
        combined_value, combined_se, confidence
    )

    return Estimate(
        value=float(combined_value),
        standard_error=combined_se,
        confidence_interval=interval,
        samples=total_samples,
    )


def parallel_estimate_mean(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    total_samples: int,
    workers: int | None = None,
    seed: int | None = None,
    confidence: float = 0.95,
    backend: str = "process",
) -> Estimate:
    """Estimate the expectation of a function using independent workers.

Each worker calls ``estimate_mean`` with its own independently derived
seed and assigned portion of the total sample count. Worker estimates
are combined using pooled sample variance, including both within-worker
and between-worker variation.

This callback-based estimator is implemented in Python. Its ``backend``
selects serial, thread or process execution; it does not select the
optional native C++ backend.

Args:
    function: Vectorised function evaluated on samples produced by
        ``sampler``. It must return one output per sampled input.
    sampler: Callable accepting a sample count and a NumPy generator,
        returning the sampled inputs.
    total_samples: Total number of observations. Must be at least two.
    workers: Maximum number of workers. If ``None``, one worker is used
        for serial execution or the available CPU count for parallel
        execution. The effective worker count cannot exceed half the
        total sample count.
    seed: Optional non-negative seed used to derive worker seeds.
    confidence: Confidence level strictly between zero and one.
    backend: Execution mode: ``"serial"``, ``"thread"`` or ``"process"``.

Returns:
    Estimate: Combined estimate, standard error, normal-approximation
        confidence interval and total sample count.

Raises:
    TypeError: If ``total_samples``, ``workers`` or ``seed`` has an
        invalid integer type, or either callback is not callable.
    ValueError: If the sample count, confidence level, seed or backend
        is invalid, or the pooled sample variance cannot be formed.
    FloatingPointError: If the pooled sample variance is invalid.

Notes:
    Process execution requires ``function`` and ``sampler`` to be
    serialisable. The confidence interval uses a normal approximation."""
    total_samples = _validate_integer(
        total_samples, "total_samples", minimum=2
    )
    seed = _validate_seed(seed)
    confidence = _validate_confidence(confidence)

    if not callable(function):
        raise TypeError("function must be callable")
    if not callable(sampler):
        raise TypeError("sampler must be callable")

    if backend not in {"serial", "thread", "process"}:
        raise ValueError(
            "backend must be 'serial', 'thread', or 'process'"
        )

    if workers is None:
        workers = 1 if backend == "serial" else (os.cpu_count() or 1)

    workers = _validate_integer(workers, "workers")

    if backend == "serial":
        workers = 1

    workers = min(workers, total_samples // 2)

    sample_counts = _partition_samples(total_samples, workers)
    worker_seeds = _spawn_seeds(workers, seed)

    if backend == "serial":
        results = [
            _worker_estimate(
                function,
                sampler,
                sample_counts[0],
                worker_seeds[0],
                confidence,
            )
        ]
    else:
        executor_class = (
            ThreadPoolExecutor if backend == "thread"
            else ProcessPoolExecutor
        )

        with executor_class(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _worker_estimate,
                    function,
                    sampler,
                    sample_counts[index],
                    worker_seeds[index],
                    confidence,
                )
                for index in range(workers)
            ]

            results = [future.result() for future in futures]

    return _combine_estimates(results, confidence)


# Native C++ parallel operations


def parallel_uniform_samples(
    count: int,
    seed: int | None = None,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Generate uniform random samples on the interval [0, 1).

The selected backend performs the sampling operation. ``"auto"`` uses
the native implementation when available and compatible, otherwise it
uses Python. ``"python"`` forces the Python implementation, while
``"cpp"`` requires the native implementation.

Args:
    count: Number of samples to generate. Must be a positive integer.
    seed: Optional non-negative seed. If ``None``, a seed is generated
        from NumPy entropy before dispatch.

Returns:
    numpy.ndarray: One-dimensional array containing ``count`` finite
        samples in the interval [0, 1).

Raises:
    TypeError: If ``count`` or a supplied ``seed`` is not an integer.
    ValueError: If ``count`` is less than one, ``seed`` is negative,
        or the selected native operation returns invalid samples.
    RuntimeError: If ``backend="cpp"`` is requested but the native
        implementation is unavailable."""
    count = _validate_integer(count, "count")
    seed = _resolve_seed(_validate_seed(seed))

    def python_call() -> np.ndarray:
        return np.random.default_rng(seed).uniform(0.0, 1.0, count)

    return dispatch(
        "parallel_uniform_samples",
        backend=backend,
        python_call=python_call,
        cpp_call=lambda: _validate_native_samples(
            cpp_function("parallel_uniform_samples")(count, seed),
            count,
            "parallel_uniform_samples",
        ),
    )




def parallel_normal_samples(
    count: int,
    mean: float = 0.0,
    standard_deviation: float = 1.0,
    seed: int | None = None,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Generate normally distributed random samples.

Samples follow a normal distribution with the specified mean and
standard deviation. The selected backend controls whether the Python
or compatible native implementation performs the operation.

Args:
    count: Number of samples to generate. Must be a positive integer.
    mean: Finite location parameter of the normal distribution.
    standard_deviation: Finite, non-negative scale parameter.
    seed: Optional non-negative seed. If ``None``, a seed is generated
        from NumPy entropy before dispatch.
    backend: Backend selection: ``"auto"``, ``"python"`` or ``"cpp"``.

Returns:
    numpy.ndarray: One-dimensional array containing ``count`` samples.

Raises:
    TypeError: If ``count`` or a supplied ``seed`` is not an integer.
    ValueError: If a parameter is invalid or the selected native
        operation returns invalid samples.
    RuntimeError: If ``backend="cpp"`` is requested but the native
        implementation is unavailable."""
    count = _validate_integer(count, "count")
    mean = _validate_finite_real(mean, "mean")
    standard_deviation = _validate_finite_real(
        standard_deviation, "standard_deviation"
    )

    if standard_deviation < 0.0:
        raise ValueError("standard_deviation must be non-negative")

    seed = _resolve_seed(_validate_seed(seed))

    def python_call() -> np.ndarray:
        return np.random.default_rng(seed).normal(
            mean, standard_deviation, count
        )

    return dispatch(
        "parallel_normal_samples",
        backend=backend,
        python_call=python_call,
        cpp_call=lambda: _validate_native_samples(
            cpp_function("parallel_normal_samples")(
                count, mean, standard_deviation, seed
            ),
            count,
            "parallel_normal_samples",
        ),
    )

def parallel_mean(
    values: Any,
    *,
    backend: str = "auto",
) -> float:
    """Calculate the arithmetic mean of an existing one-dimensional array.

This is an array-based operation and is distinct from
``parallel_estimate_mean``, which estimates an expectation by sampling
through callbacks. The selected backend controls execution of the
array mean operation.

Args:
    values: Non-empty one-dimensional array-like input containing
        finite numeric values.
    backend: Backend selection: ``"auto"``, ``"python"`` or ``"cpp"``.

Returns:
    float: Arithmetic mean of the input values.

Raises:
    ValueError: If ``values`` is empty, not one-dimensional, contains
        non-finite values, or the computed result is non-finite.
    RuntimeError: If ``backend="cpp"`` is requested but the native
        implementation is unavailable."""
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError("values must be a one-dimensional array")

    if array.size == 0:
        raise ValueError("values must not be empty")

    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite numbers")

    def python_call() -> float:
        result = float(np.mean(array))

        if not np.isfinite(result):
            raise FloatingPointError("Mean is not finite")

        return result

    result = float(dispatch(
        "parallel_estimate_mean",
        backend=backend,
        python_call=python_call,
        cpp_call=lambda: cpp_function("parallel_estimate_mean")(
            array.tolist()
        ),
    ))

    if not np.isfinite(result):
        raise ValueError("Native parallel_mean returned a non-finite result.")

    return result


def parallel_pi(
    sample_count: int,
    seed: int | None = None,
    *,
    backend: str = "auto",
) -> float:
    """Estimate pi using Monte Carlo sampling in the unit square.

Uniform points are generated in the square [0, 1) x [0, 1). The fraction
that fall inside the quarter unit circle is multiplied by four to
produce the estimate. The selected backend controls the implementation.

Args:
    sample_count: Number of random points to generate. Must be positive.
    seed: Optional non-negative seed. If ``None``, a seed is generated
        from NumPy entropy before dispatch.
    backend: Backend selection: ``"auto"``, ``"python"`` or ``"cpp"``.

Returns:
    float: Monte Carlo estimate of pi.

Raises:
    TypeError: If ``sample_count`` or a supplied ``seed`` is not an integer.
    ValueError: If ``sample_count`` is invalid or the returned estimate
        is non-finite or outside the possible interval [0, 4].
    RuntimeError: If ``backend="cpp"`` is requested but the native
        implementation is unavailable.

Notes:
    The estimate has Monte Carlo sampling error and typically becomes
    more precise as the sample count increases."""
    sample_count = _validate_integer(sample_count, "sample_count")
    seed = _resolve_seed(_validate_seed(seed))

    def python_call() -> float:
        rng = np.random.default_rng(seed)
        points = rng.uniform(0.0, 1.0, size=(sample_count, 2))
        inside = np.count_nonzero(
            points[:, 0] ** 2 + points[:, 1] ** 2 <= 1.0
        )
        return float(4.0 * inside / sample_count)

    result = float(dispatch(
        "parallel_estimate_pi",
        backend=backend,
        python_call=python_call,
        cpp_call=lambda: cpp_function("parallel_estimate_pi")(
            sample_count, seed
        ),
    ))

    if not np.isfinite(result) or not 0.0 <= result <= 4.0:
        raise ValueError(
            "Native parallel_pi returned an invalid estimate."
        )

    return result