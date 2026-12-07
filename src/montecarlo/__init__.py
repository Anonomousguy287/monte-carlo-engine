"""Monte Carlo simulation and optimisation package."""

from .simulation import (
    # Core
    SimulationConfig,SimulationContext,iter_batches,
    # Estimators
    Estimate, estimate_mean, estimate_variance, estimate_probability,
    integrate, integrate_box, SequentialMean,
    # Distributions
    Distribution, ContinuousDistribution, DiscreteDistribution,
    Uniform, Normal, Exponential, Gamma, Beta, Lognormal, Weibull, 
    ChiSquared, StudentsT, MultivariateNormal, Binomial, Poisson, 
    Empirical, GaussianKDE,
    # Sampling
    box_muller, normal, uniform, exponential, inverse_transform,
    # Variance Reduction
    estimate_antithetic_uniform, estimate_control_variates, estimate_importance_sampling,
    # Convergence
    running_mean, running_variance, running_standard_error, 
    confidence_interval_evolution, check_running_mean_stability, gelman_rubin,
    # Random Walks
    time_grid, discrete_random_walk, brownian_motion, geometric_brownian_motion,
    # Parallel
    parallel_estimate_mean,
)

__version__ = "0.1.0"

__all__ = [
    # Core
    "SimulationConfig","SimulationContext","iter_batches",
    # Estimators
    "Estimate", "estimate_mean", "estimate_variance", "estimate_probability", 
    "integrate", "integrate_box", "SequentialMean",
    # Distributions
    "Distribution", "ContinuousDistribution", "DiscreteDistribution",
    "Uniform", "Normal", "Exponential", "Gamma", "Beta", "Lognormal", 
    "Weibull", "ChiSquared", "StudentsT", "MultivariateNormal", 
    "Binomial", "Poisson", "Empirical", "GaussianKDE",
    # Sampling
    "box_muller", "normal", "uniform", "exponential", "inverse_transform",
    # Variance Reduction
    "estimate_antithetic_uniform", "estimate_control_variates", "estimate_importance_sampling",
    # Convergence
    "running_mean", "running_variance", "running_standard_error", 
    "confidence_interval_evolution", "check_running_mean_stability", "gelman_rubin",
    # Random Walks
    "time_grid", "discrete_random_walk", "brownian_motion", "geometric_brownian_motion",
    # Parallel
    "parallel_estimate_mean",
]