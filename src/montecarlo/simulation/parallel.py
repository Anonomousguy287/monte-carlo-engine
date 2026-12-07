"""Parallel execution utilities for Monte Carlo simulations."""

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

import numpy as np

from .estimators import Estimate, Sampler, estimate_mean, _interval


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
    """
    if total_samples < 2:
        raise ValueError("total_samples must be at least 2")
        
    workers = workers or os.cpu_count() or 1
    if workers < 1:
        raise ValueError("workers must be at least 1")
        
    # If there are fewer samples than workers, reduce the workers
    if total_samples < workers:
        workers = total_samples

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
    interval = _interval(combined_value, combined_se, confidence)

    return Estimate(
        value=combined_value,
        standard_error=combined_se,
        confidence_interval=interval,
        samples=total_n,
    )