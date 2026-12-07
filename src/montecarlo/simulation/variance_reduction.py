"""Variance reduction techniques for Monte Carlo estimation."""

from typing import Callable

import numpy as np

from .estimators import Estimate, _interval, _summarise


def estimate_antithetic_uniform(
    function: Callable[[np.ndarray], np.ndarray],
    transform: Callable[[np.ndarray], np.ndarray],
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:

    """Estimate E[function(X)] using Antithetic Variates.
    
    `transform` must be a function that takes uniform samples U in [0,1] 
    and returns X ~ p(x) using the inverse CDF. 
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")
    if samples % 2 != 0:
        raise ValueError("samples must be even for antithetic variates")

    rng = np.random.default_rng(seed)
    half_samples = samples // 2
    
    u = rng.random(half_samples)
    u_anti = 1.0 - u
    
    x1 = transform(u)
    x2 = transform(u_anti)
    
    y1 = function(x1)
    y2 = function(x2)
    
    # Average the pairs
    y_avg = 0.5 * (y1 + y2)
    
    return _summarise(y_avg, confidence)


def estimate_control_variates(
    function: Callable[[np.ndarray], np.ndarray],
    control: Callable[[np.ndarray], np.ndarray],
    control_mean: float,
    sampler: Callable[[int, np.random.Generator], np.ndarray],
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:

    """Estimate E[function(X)] using Control Variates.
    
    `control` is a function with known expectation `control_mean`.
    We compute the optimal coefficient `c` to subtract the variance of the control.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")

    rng = np.random.default_rng(seed)
    x = sampler(samples, rng)
    
    y = function(x)
    z = control(x)
    
    # Calculate optimal coefficient c* = Cov(Y, Z) / Var(Z)
    cov_matrix = np.cov(y, z)
    cov_yz = cov_matrix[0, 1]
    var_z = cov_matrix[1, 1]
    
    if var_z == 0:
        c = 0.0
    else:
        c = cov_yz / var_z
        
    # Adjusted estimator
    y_adj = y - c * (z - control_mean)
    
    return _summarise(y_adj, confidence)


def estimate_importance_sampling(
    function: Callable[[np.ndarray], np.ndarray],
    target_pdf: Callable[[np.ndarray], np.ndarray],
    proposal_pdf: Callable[[np.ndarray], np.ndarray],
    sampler: Callable[[int, np.random.Generator], np.ndarray],
    samples: int,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:

    """Estimate E[function(X)] using Importance Sampling.
    
    Samples are drawn from `proposal_pdf`, and weighted by the ratio 
    target_pdf / proposal_pdf. This is highly effective for rare events.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")

    rng = np.random.default_rng(seed)
    x = sampler(samples, rng)
    
    weights = target_pdf(x) / proposal_pdf(x)
    
    # Guard against division by zero
    if np.any(~np.isfinite(weights)):
        raise ValueError("Weights contain non-finite values. Check PDFs.")
        
    y = function(x) * weights
    
    return _summarise(y, confidence)