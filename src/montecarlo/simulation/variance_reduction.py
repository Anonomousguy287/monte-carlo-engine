"""Variance reduction techniques for Monte Carlo estimation."""

from typing import Callable

import numpy as np
from statistics import NormalDist

from .estimators import Estimate


def _summarise(values: np.ndarray, confidence: float) -> Estimate:
    
    """Internal helper to calculate the estimate safely without private imports."""
    if not np.all(np.isfinite(values)):
        raise ValueError("Observations contain non-finite values (NaN or Inf)")
        
    n = len(values)
    if n < 2:
        raise ValueError("At least 2 observations are required")
        
    value = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    interval = (value - z * se, value + z * se)
    
    return Estimate(value, se, interval, n)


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
    
    Note: `samples` refers to the total number of function evaluations. 
    This function will generate N/2 independent pairs.
    
    Variance reduction is not mathematically guaranteed for all functions. 
    It is most effective when `function(x)` is monotonic.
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
    
    if x1.shape != (half_samples,) or x2.shape != (half_samples,):
        raise ValueError("transform must return a 1D array of shape (samples/2,)")
        
    y1 = function(x1)
    y2 = function(x2)
    
    if y1.shape != (half_samples,) or y2.shape != (half_samples,):
        raise ValueError("function must return a 1D array of shape (samples/2,)")
    
    # Average the pairs to create N/2 independent observations
    y_avg = 0.5 * (y1 + y2)
    
    return _summarise(y_avg, confidence)


def estimate_control_variates(
    function: Callable[[np.ndarray], np.ndarray],
    control: Callable[[np.ndarray], np.ndarray],
    control_mean: float,
    sampler: Callable[[int, np.random.Generator], np.ndarray],
    samples: int,
    pilot_samples: int | None = None,
    seed: int | None = None,
    confidence: float = 0.95,
) -> Estimate:

    """Estimate E[function(X)] using Control Variates.
    
    `control` is a function with a known expectation `control_mean`.
    We compute the optimal coefficient `c` to subtract the variance of the control.
    
    If `pilot_samples` is provided, the optimal coefficient `c` is estimated 
    using a separate pilot run to avoid bias in the main estimation.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")

    rng = np.random.default_rng(seed)
    
    # 1. Estimate the optimal coefficient `c` (using pilot if provided)
    if pilot_samples is not None:
        if pilot_samples < 2:
            raise ValueError("pilot_samples must be at least 2")
            
        x_pilot = sampler(pilot_samples, rng)
        y_pilot = function(x_pilot)
        z_pilot = control(x_pilot)
        
        if not np.all(np.isfinite(y_pilot)) or not np.all(np.isfinite(z_pilot)):
            raise ValueError("Pilot observations contain non-finite values")
            
        cov_pilot = np.cov(y_pilot, z_pilot)
        var_z_pilot = cov_pilot[1, 1]
        c = cov_pilot[0, 1] / var_z_pilot if var_z_pilot > 0 else 0.0
    else:
        c = None  # Will estimate on the main sample

    # 2. Generate main samples
    x = sampler(samples, rng)
    y = function(x)
    z = control(x)
    
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(z)):
        raise ValueError("Main observations contain non-finite values")

    # If no pilot sample was used, estimate `c` from the main sample
    if c is None:
        cov_matrix = np.cov(y, z)
        var_z = cov_matrix[1, 1]
        c = cov_matrix[0, 1] / var_z if var_z > 0 else 0.0
        
    # 3. Adjusted estimator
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
    
    target_vals = target_pdf(x)
    proposal_vals = proposal_pdf(x)
    
    # Validate PDF shapes and values
    if target_vals.shape != (samples,) or proposal_vals.shape != (samples,):
        raise ValueError("PDFs must return a 1D array of shape (samples,)")
        
    if np.any(target_vals < 0) or np.any(proposal_vals < 0):
        raise ValueError("PDFs must be non-negative")
        
    if not np.all(np.isfinite(target_vals)) or not np.all(np.isfinite(proposal_vals)):
        raise ValueError("PDFs must return finite values")

    # Check for zero proposal density where target density contributes
    if np.any((proposal_vals == 0) & (target_vals > 0)):
        raise ValueError(
            "Proposal density is zero where target density is positive. "
            "This will bias the estimate. Use a proposal with heavier tails."
        )
        
    # Safely calculate weights (avoiding division by zero warnings)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(proposal_vals > 0, target_vals / proposal_vals, 0.0)
        
    y = function(x) * weights
    
    return _summarise(y, confidence)