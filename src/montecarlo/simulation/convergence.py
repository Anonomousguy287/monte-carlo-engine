"""Convergence diagnostics for Monte Carlo simulations."""

from typing import Callable

import numpy as np


def gelman_rubin(
    chains: np.ndarray,
) -> float:

    """Calculate the Gelman-Rubin diagnostic (R-hat) for multiple chains.
    
    `chains` should be a 2D array of shape (num_chains, num_samples).
    Values close to 1.0 (usually < 1.05) indicate convergence.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 2:
        raise ValueError("chains must be a 2D array (num_chains, num_samples)")
        
    m, n = chains.shape
    if m < 2 or n < 2:
        raise ValueError("Require at least 2 chains and 2 samples per chain")

    # Chain means
    chain_means = np.mean(chains, axis=1)
    overall_mean = np.mean(chain_means)
    
    # Between-chain variance (B)
    B = n * np.var(chain_means, ddof=1)
    
    # Within-chain variance (W)
    W = np.mean(np.var(chains, axis=1, ddof=1))
    
    # Estimated marginal posterior variance
    var_hat = ((n - 1) / n) * W + (1 / n) * B
    
    if W == 0:
        return 1.0
        
    return float(np.sqrt(var_hat / W))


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


def check_convergence(
    values: np.ndarray,
    tolerance: float = 0.01,
    window: int = 1000,
) -> bool:

    """Check if the running mean has stabilized within `tolerance`.
    
    Compares the mean of the first half of the last `window` samples 
    to the mean of the second half.
    """
    if len(values) < 2 * window:
        return False
        
    recent = values[-2 * window:]
    first_half_mean = np.mean(recent[:window])
    second_half_mean = np.mean(recent[window:])
    
    diff = abs(first_half_mean - second_half_mean)
    scale = max(abs(first_half_mean), 1e-9)
    
    return bool(diff / scale < tolerance)