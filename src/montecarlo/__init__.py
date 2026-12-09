
"""
Monte Carlo simulation and optimisation package.
"""

# Simulation

from .simulation import (
    # Core
    SimulationConfig,
    SimulationContext,
    iter_batches,

    # Estimators
    Estimate,
    estimate_mean,
    estimate_variance,
    estimate_probability,
    integrate,
    integrate_box,
    SequentialMean,

    # Distributions
    Distribution,
    ContinuousDistribution,
    DiscreteDistribution,
    Uniform,
    Normal,
    Exponential,
    Gamma,
    Beta,
    Lognormal,
    Weibull,
    ChiSquared,
    StudentsT,
    MultivariateNormal,
    Binomial,
    Poisson,
    Empirical,
    GaussianKDE,

    # Sampling
    box_muller,
    normal,
    uniform,
    exponential,
    inverse_transform,

    # Variance Reduction
    estimate_antithetic_uniform,
    estimate_control_variates,
    estimate_importance_sampling,

    # Convergence
    running_mean,
    running_variance,
    running_standard_error,
    confidence_interval_evolution,
    check_running_mean_stability,
    gelman_rubin,

    # Random Walks
    time_grid,
    discrete_random_walk,
    brownian_motion,
    geometric_brownian_motion,

    # Parallel
    parallel_estimate_mean,
)


# Optimisation

# from .optimisation import(

# )




# Package version

__version__ = "0.1.0"


# Public API

__all__ = [
    # Simulation - Core
    "SimulationConfig",
    "SimulationContext",
    "iter_batches",

    # Simulation - Estimators
    "Estimate",
    "estimate_mean",
    "estimate_variance",
    "estimate_probability",
    "integrate",
    "integrate_box",
    "SequentialMean",

    # Simulation - Distributions
    "Distribution",
    "ContinuousDistribution",
    "DiscreteDistribution",
    "Uniform",
    "Normal",
    "Exponential",
    "Gamma",
    "Beta",
    "Lognormal",
    "Weibull",
    "ChiSquared",
    "StudentsT",
    "MultivariateNormal",
    "Binomial",
    "Poisson",
    "Empirical",
    "GaussianKDE",

    # Simulation - Sampling
    "box_muller",
    "normal",
    "uniform",
    "exponential",
    "inverse_transform",

    # Simulation - Variance Reduction
    "estimate_antithetic_uniform",
    "estimate_control_variates",
    "estimate_importance_sampling",

    # Simulation - Convergence
    "running_mean",
    "running_variance",
    "running_standard_error",
    "confidence_interval_evolution",
    "check_running_mean_stability",
    "gelman_rubin",

    # Simulation - Random Walks
    "time_grid",
    "discrete_random_walk",
    "brownian_motion",
    "geometric_brownian_motion",

    # Simulation - Parallel
    "parallel_estimate_mean",

    # Optimisation - Shared Foundations
    "OptimisationConfig",
    "ConvergenceCriteria",
    "OptimisationResult",
    "Optimiser",

    # Optimisation - Package
    "optimisation",

]
