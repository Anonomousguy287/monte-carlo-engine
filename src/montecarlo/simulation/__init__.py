"""Simulation module for Monte Carlo estimation, sampling, and distributions."""
from .core import (
    SimulationConfig,
    SimulationContext,
    iter_batches,
)

from .estimators import (
    Estimate,
    estimate_mean,
    estimate_variance,
    estimate_probability,
    integrate,
    integrate_box,
    SequentialMean,
)
from .distributions import (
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
)
from .sampling import (
    box_muller,
    normal,
    uniform,
    exponential,
    inverse_transform,
)
from .variance_reduction import (
    estimate_antithetic_uniform,
    estimate_control_variates,
    estimate_importance_sampling,
)
from .convergence import (
    running_mean,
    running_variance,
    running_standard_error,
    confidence_interval_evolution,
    check_running_mean_stability,
    gelman_rubin,
)
from .random_walks import (
    time_grid,
    discrete_random_walk,
    brownian_motion,
    geometric_brownian_motion,
)
from .parallel import (
    parallel_estimate_mean,
)

__all__ = [
    # Core
    "SimulationConfig",
    "SimulationContext",
    "iter_batches",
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