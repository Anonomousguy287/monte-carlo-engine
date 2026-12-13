"""Simulation modules"""

from .core import (
    SimulationConfig,
    SimulationContext,
    iter_batches,
)

from .estimators import (
    Sampler,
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
    RNG,
    Array,
    box_muller,
    normal,
    uniform,
    exponential,
    inverse_transform,
    rejection_sampling,
    metropolis_hastings,
    gibbs_sampling,
    multivariate_normal,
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
    convergence_rate,
    error_vs_sample_size,
    compare_variance_reduction,
    check_repeatability,
    gelman_rubin,
)

from .random_walks import (
    time_grid,
    discrete_random_walk,
    brownian_motion,
    geometric_brownian_motion,
    euler_maruyama,
    diffusion_process,
    particle_transport,
)

from .parallel import (
    spawn_generators,
    batch_simulation,
    parallel_estimate_mean,
)

__all__ = [
    # Core
    "SimulationConfig",
    "SimulationContext",
    "iter_batches",

    # Estimators
<<<<<<< HEAD
    "Sampler", "Estimate", "estimate_mean", "estimate_variance", "estimate_probability", 
    "integrate", "integrate_box", "SequentialMean",
=======
    "Sampler",
    "Estimate",
    "estimate_mean",
    "estimate_variance",
    "estimate_probability",
    "integrate",
    "integrate_box",
    "SequentialMean",

>>>>>>> feature/simulation-core
    # Distributions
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

    # Sampling
    "RNG",
    "Array",
    "box_muller",
    "normal",
    "uniform",
    "exponential",
    "inverse_transform",
    "rejection_sampling",
    "metropolis_hastings",
    "gibbs_sampling",
    "multivariate_normal",

    # Variance Reduction
    "estimate_antithetic_uniform",
    "estimate_control_variates",
    "estimate_importance_sampling",

    # Convergence
    "running_mean",
    "running_variance",
    "running_standard_error",
    "confidence_interval_evolution",
    "check_running_mean_stability",
    "convergence_rate",
    "error_vs_sample_size",
    "compare_variance_reduction",
    "check_repeatability",
    "gelman_rubin",

    # Random Walks
    "time_grid",
    "discrete_random_walk",
    "brownian_motion",
    "geometric_brownian_motion",
    "euler_maruyama",
    "diffusion_process",
    "particle_transport",

    # Parallel
    "spawn_generators",
    "batch_simulation",
    "parallel_estimate_mean",
]