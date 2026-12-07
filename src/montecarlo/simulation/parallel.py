"""Parallel execution utilities for Monte Carlo simulations."""

import os
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist
from typing import Callable

import numpy as np

from .estimators import Estimate, Sampler, estimate_mean


def _calculate_interval(
    value: float, 
    standard_error: float, 
    confidence: float
) -> tuple[float, float]:
    
    """Internal helper to calculate the confidence interval without private imports."""
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    return (value - z * standard_error, value + z * standard_error)


def _worker_estimate(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    samples: int,
    seed: int,
    confidence: float,
) -> Estimate:

    """Internal worker function to run a single estimation task."""
    
    return estimate_mean(
        function=function,
        sampler=sampler,
        samples=samples,
        seed=seed,
        confidence=confidence,
    )


def parallel_estimate_mean(
    function: Callable[[np.ndarray], np.ndarray],
    sampler: Sampler,
    total_samples: int,
    workers: int | None = None,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:

    """Estimate E[function(X)] in parallel across multiple CPU cores.
    
    Splits the workload into chunks, runs them in parallel processes, 
    and combines the results using the Law of Total Variance.
    
    Important Requirements:
    - `function` and `sampler` must be picklable. This means you cannot 
      use lambdas or locally defined closures; they must be module-level functions.
    - On systems using the 'spawn' start method (Windows, macOS), the entry 
      point of your script must be guarded with `if __name__ == "__main__":`.
      
    Performance Note: 
    Starting processes has overhead. Parallel execution is only faster than 
    serial execution for computationally heavy functions or large sample sizes. 
    
    Reproducibility Note:
    Changing the number of `workers` changes how the samples are partitioned 
    and generated, so results will not be bit-for-bit identical across 
    different worker counts, even with the same master `seed`.
    """
    if isinstance(total_samples, bool) or not isinstance(total_samples, int) or total_samples < 2:
        raise ValueError("total_samples must be an integer >= 2")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1")

    # Fix: Only use os.cpu_count() if workers is None. Do not silently 
    # swallow workers=0.
    if workers is None:
        workers = os.cpu_count() or 1
        
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    # Fix: Cap workers to ensure every worker gets at least 2 samples.
    # estimate_mean requires a minimum of 2 samples to calculate variance.
    max_safe_workers = total_samples // 2
    if workers > max_safe_workers:
        workers = max_safe_workers

    # Calculate base samples and remainder to distribute evenly
    base_samples = total_samples // workers
    remainder = total_samples % workers
    
    # Spawn independent, non-overlapping random seeds for each worker
    seed_sequence = np.random.SeedSequence(seed)
    child_seeds = seed_sequence.spawn(workers)

    futures = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i in range(workers):
            # Distribute the remainder among the first few workers
            worker_samples = base_samples + (1 if i < remainder else 0)
            
            # Generate a single integer seed for the worker
            worker_seed = int(child_seeds[i].generate_state(1)[0])
            
            futures.append(
                executor.submit(
                    _worker_estimate,
                    function,
                    sampler,
                    worker_samples,
                    worker_seed,
                    confidence,
                )
            )

    # Collect results
    results = [future.result() for future in futures]
    
    # Combine the independent estimates
    total_n = sum(res.samples for res in results)
    
    # 1. Pooled Mean: Weighted by the number of samples
    combined_value = sum(res.value * res.samples for res in results) / total_n
    
    # 2. Pooled Variance: Using the Law of Total Variance
    # Var(mean) = Sum( n_i^2 * se_i^2 ) / N^2
    combined_var = sum((res.standard_error ** 2) * (res.samples ** 2) for res in results)
    combined_se = float(np.sqrt(combined_var) / total_n)
    
    # 3. Calculate the final confidence interval
    interval = _calculate_interval(combined_value, combined_se, confidence)

    return Estimate(
        value=combined_value,
        standard_error=combined_se,
        confidence_interval=interval,
        samples=total_n,
    )