"""Convergence diagnostics for Monte Carlo simulations."""

from typing import Callable
from statistics import NormalDist

import numpy as np


# General IID Monte Carlo Diagnostics

def running_mean(
    values: np.ndarray,
) -> np.ndarray:

    """Calculate the running (cumulative) mean of an array.
    
    Useful for plotting to visually check if the estimator has stabilized.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("values must be a 1D array")
        
    return np.cumsum(values) / np.arange(1, len(values) + 1)


def running_variance(
    values: np.ndarray,
) -> np.ndarray:

    """Calculate the running (cumulative) sample variance.
    
    Note: This uses the naive E[X^2] - E[X]^2 formula, which can suffer 
    from catastrophic cancellation for large values. For standard Monte 
    Carlo (values roughly O(1)), this is perfectly safe and fast.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("values must be a 1D array")
        
    n = np.arange(1, len(values) + 1)
    running_sum = np.cumsum(values)
    running_sum_sq = np.cumsum(values**2)
    
    # Sample variance with Bessel's correction (ddof=1)
    variance = np.zeros_like(running_sum, dtype=float)

    # Filtering 0 condition
    variance[1:] = (
        running_sum_sq[1:]
        - (running_sum[1:] ** 2) / n[1:]
    ) / (n[1:] - 1)

    return variance


def running_standard_error(
    values: np.ndarray,
) -> np.ndarray:

    """Calculate the running standard error of the mean (s / sqrt(N))."""
    variance = running_variance(values)
    n = np.arange(1, len(values) + 1)
    
    se = np.zeros_like(variance)
    se[1:] = np.sqrt(variance[1:] / n[1:])
    return se


def confidence_interval_evolution(
    values: np.ndarray,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:

    """Calculate the evolving confidence interval bounds as N increases.
    
    Returns a tuple of (lower_bounds, upper_bounds).
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
        
    means = running_mean(values)
    ses = running_standard_error(values)
    
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    
    # The first element (N=1) has no SE, so we set the interval to the value itself
    lower = np.zeros_like(means)
    upper = np.zeros_like(means)
    
    lower[0] = means[0]
    upper[0] = means[0]
    lower[1:] = means[1:] - z * ses[1:]
    upper[1:] = means[1:] + z * ses[1:]
    
    return lower, upper


def check_running_mean_stability(
    values: np.ndarray,
    rel_tolerance: float = 0.01,
    abs_tolerance: float = 1e-6,
    window: int = 1000,
) -> bool:

    """Check if the running mean has stabilized within the given tolerances.
    
    This is a heuristic, not a formal proof of convergence. It compares 
    the mean of the first half of the last `window` samples to the mean 
    of the second half.
    
    The `abs_tolerance` is crucial to prevent false positives when the 
    expected value is close to zero.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 2 * window:
        return False
        
    recent = values[-2 * window:]
    first_half_mean = np.mean(recent[:window])
    second_half_mean = np.mean(recent[window:])
    
    diff = abs(first_half_mean - second_half_mean)
    scale = max(abs(first_half_mean), abs(second_half_mean))
    
    # Stable if the difference is small relative to the mean OR 
    # if the difference is absolutely tiny (handles the mean ~ 0 case)
    return bool((diff / max(scale, 1e-9) < rel_tolerance) or (diff < abs_tolerance))


# MCMC-specific Diagnostics

def gelman_rubin(
    chains: np.ndarray,
) -> float:

    """Calculate the Gelman-Rubin diagnostic (R-hat) for multiple MCMC chains.
    
    `chains` should be a 2D array of shape (num_chains, num_samples).
    Values close to 1.0 (usually < 1.05) indicate convergence.
    
    If chains are stuck at different constant values, this returns `inf` 
    to correctly indicate non-convergence.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 2:
        raise ValueError("chains must be a 2D array (num_chains, num_samples)")
        
    m, n = chains.shape
    if m < 2 or n < 2:
        raise ValueError("Require at least 2 chains and 2 samples per chain")

    chain_means = np.mean(chains, axis=1)
    overall_mean = np.mean(chain_means)
    
    # Between-chain variance (B)
    B = n * np.var(chain_means, ddof=1)
    
    # Within-chain variance (W)
    W = np.mean(np.var(chains, axis=1, ddof=1))
    
    # Handle the edge case where all chains are perfectly constant
    if W == 0:
        if B == 0:
            # All chains are identical and constant -> perfectly converged
            return 1.0
        else:
            # Chains are stuck at different constant values -> failed to converge
            return float("inf")
            
    # Estimated marginal posterior variance
    var_hat = ((n - 1) / n) * W + (1 / n) * B
    
    return float(np.sqrt(var_hat / W))