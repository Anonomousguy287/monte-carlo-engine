
"""Parallel execution utilities for Monte Carlo simulations.

Supports batch execution, multithreading, multiprocessing, independent
random-number streams, and optional MPI-based distributed estimation.

For process-based execution, functions passed to workers must be picklable.
In scripts using the spawn start method, protect the entry point with:

    if __name__ == "__main__":
        ...

MPI support requires the optional mpi4py package. Every MPI rank must call
mpi_parallel_estimate_mean collectively.
"""

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from numbers import Integral
from statistics import NormalDist
from typing import Any, Callable

import numpy as np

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
    """Create independent reproducible random-number generators.

    Each generator receives a child SeedSequence, making this suitable
    for assigning independent random streams to simulation workers.

    Args:
        streams: Number of generators to create.
        seed: Optional master seed.

    Returns:
        A list of independent NumPy Generator instances.
    """
    streams = _validate_integer(streams, "streams")
    seed = _validate_seed(seed)

    seed_sequence = np.random.SeedSequence(seed)
    child_sequences = seed_sequence.spawn(streams)

    return [
        np.random.default_rng(child_sequence)
        for child_sequence in child_sequences
    ]


def _spawn_seeds(
    count: int,
    seed: int | None,
) -> list[int]:
    """Generate independent integer seeds for execution tasks."""
    generators = spawn_generators(count, seed)

    return [
        int(generator.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
        for generator in generators
    ]


def _partition_samples(
    total_samples: int,
    workers: int,
) -> list[int]:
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
    """Run a simulation function over a sequence of independent batches.

    The simulation function must accept:

        function(batch_samples, rng)

    Args:
        function: Function executed once per batch.
        total_samples: Total number of observations to simulate.
        batch_size: Maximum number of observations per batch.
        workers: Number of worker threads or processes.
        backend: "serial", "thread", or "process".
        seed: Optional master seed.

    Returns:
        A list of batch results in their original batch order.

    Notes:
        Process-based execution requires a picklable function.
        The final batch may contain fewer observations than batch_size.
    """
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
        result.value * result.samples
        for result in results
    ) / total_samples

    # Recover each worker's sample variance from its standard error.
    within_group_ss = sum(
        (result.samples - 1)
        * result.standard_error**2
        * result.samples
        for result in results
    )

    # Account for differences between the worker sample means.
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
        combined_value,
        combined_se,
        confidence,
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
    """Estimate E[function(X)] using parallel Monte Carlo simulation.

    Args:
        function: Function evaluated on sampled observations.
        sampler: Function generating observations from a NumPy Generator.
        total_samples: Total number of observations.
        workers: Number of worker threads or processes.
        seed: Optional master seed.
        confidence: Confidence level for the returned interval.
        backend: "serial", "thread", or "process".

    Returns:
        An Estimate containing the combined mean, standard error,
        confidence interval, and total sample count.

    Notes:
        Each worker receives an independent random-number stream.
        Results are reproducible for a fixed seed and worker count.
        Changing the worker count changes the stream partitioning.

        Process-based execution requires function and sampler to be
        picklable. Protect script entry points with an if __name__
        == "__main__" guard when using spawn-based multiprocessing.
    """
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

    # Every worker needs at least two observations for sample variance.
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

__all__ = [
    "spawn_generators",
    "batch_simulation",
    "parallel_estimate_mean",
]