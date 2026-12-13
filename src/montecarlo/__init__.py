"""
Monte Carlo simulation and optimisation package.
"""

# Package version
__version__ = "0.1.0"


# Simulation API

from .simulation import (
    # Core
    SimulationConfig,
    SimulationContext,
    iter_batches,

    # Estimators
    Sampler,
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
    RNG,
    box_muller,
    normal,
    uniform,
    exponential,
    inverse_transform,
    rejection_sampling,
    metropolis_hastings,
    gibbs_sampling,
    multivariate_normal,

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
    convergence_rate as simulation_convergence_rate,
    error_vs_sample_size,
    compare_variance_reduction,
    check_repeatability,
    gelman_rubin,

    # Random Walks
    time_grid,
    discrete_random_walk,
    brownian_motion,
    geometric_brownian_motion,
    euler_maruyama,
    diffusion_process,
    particle_transport,

    # Parallel
    spawn_generators,
    batch_simulation,
    parallel_estimate_mean,
)


# Optimisation API

from .optimisation import (
    # Base
    Array,
    ObjectiveFunction,
    evaluate_objective,
    OptimisationConfig,
    ConvergenceCriteria,
    OptimisationResult,
    Optimiser,

    # Constrained
    ConstraintFunction,
    ProjectionFunction,
    PenaltyMethod,
    BarrierMethod,
    InteriorPointMethod,
    AugmentedLagrangianMethod,
    ProjectedGradientDescent,
    ActiveSetMethod,
    LagrangeMultiplierMethod,
    KKTConditions,
    SequentialQuadraticProgramming,
    LinearProgramming,
    QuadraticProgramming,
    ConvexOptimisation,

    # Derivative-free
    RandomSearch,
    GridSearch,
    NelderMead,
    SimulatedAnnealing,
    DifferentialEvolution,
    ParticleSwarmOptimisation,
    GeneticAlgorithm,
    PowellMethod,
    minimize_scalar_along_direction,
    PatternSearch,
    HookeJeeves,
    BayesianOptimisation,
    CMAES,

    # Diagnostics
    check_gradient,
    convergence_rate,
    compare_convergence,
    constraint_violation,
    compare_iterations,
    FunctionEvaluationCounter,
    analyse_initial_conditions,
    analyse_hyperparameters,
    check_numerical_stability,
    compare_with_scipy,

    # Gradient-based
    numerical_gradient,
    numerical_hessian,
    GradientDescent,
    StochasticGradientDescent,
    MiniBatchGradientDescent,
    Momentum,
    NesterovAcceleratedGradient,
    Adagrad,
    RMSProp,
    Adam,
    AdamW,
    BFGS,
    LBFGS,
    LBFGSOptimiser,
    ConjugateGradient,
    NewtonMethod,
    CoordinateDescent,

    # Stochastic
    StochasticObjective,
    GradientFunction,
    StochasticApproximation,
    SPSA,
    NoisyStochasticGradientDescent,
    SampleAverageApproximation,
    ranking_and_selection,
    ResponseSurfaceMethodology,
    NoisyEvolutionaryOptimisation,
    compare_with_common_random_numbers,
    VarianceReducedGradient,
    VarianceReducedStochasticGradientDescent,
    RobustOptimisation,
    OptimisationUnderUncertainty,
    BayesianOptimisationOfSimulation,
)


# Public API

__all__ = [
    "__version__",

    # Simulation API


    # Simulation: Core
    "SimulationConfig",
    "SimulationContext",
    "iter_batches",

    # Simulation: Estimators
    "Sampler",
    "Estimate",
    "estimate_mean",
    "estimate_variance",
    "estimate_probability",
    "integrate",
    "integrate_box",
    "SequentialMean",

    # Simulation: Distributions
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

    # Simulation: Sampling
    "RNG",
    "box_muller",
    "normal",
    "uniform",
    "exponential",
    "inverse_transform",
    "rejection_sampling",
    "metropolis_hastings",
    "gibbs_sampling",
    "multivariate_normal",

    # Simulation: Variance Reduction
    "estimate_antithetic_uniform",
    "estimate_control_variates",
    "estimate_importance_sampling",

    # Simulation: Convergence
    "running_mean",
    "running_variance",
    "running_standard_error",
    "confidence_interval_evolution",
    "check_running_mean_stability",
    "simulation_convergence_rate",
    "error_vs_sample_size",
    "compare_variance_reduction",
    "check_repeatability",
    "gelman_rubin",

    # Simulation: Random Walks
    "time_grid",
    "discrete_random_walk",
    "brownian_motion",
    "geometric_brownian_motion",
    "euler_maruyama",
    "diffusion_process",
    "particle_transport",

    # Simulation: Parallel
    "spawn_generators",
    "batch_simulation",
    "parallel_estimate_mean",

    # Optimisation: Base

    # Optimisation API

    # Base
    "Array",
    "ObjectiveFunction",
    "evaluate_objective",
    "OptimisationConfig",
    "ConvergenceCriteria",
    "OptimisationResult",
    "Optimiser",

    # Optimisation: Constrained
    "ConstraintFunction",
    "ProjectionFunction",
    "PenaltyMethod",
    "BarrierMethod",
    "InteriorPointMethod",
    "AugmentedLagrangianMethod",
    "ProjectedGradientDescent",
    "ActiveSetMethod",
    "LagrangeMultiplierMethod",
    "KKTConditions",
    "SequentialQuadraticProgramming",
    "LinearProgramming",
    "QuadraticProgramming",
    "ConvexOptimisation",

    # Optimisation: Derivative-free
    "RandomSearch",
    "GridSearch",
    "NelderMead",
    "SimulatedAnnealing",
    "DifferentialEvolution",
    "ParticleSwarmOptimisation",
    "GeneticAlgorithm",
    "PowellMethod",
    "minimize_scalar_along_direction",
    "PatternSearch",
    "HookeJeeves",
    "BayesianOptimisation",
    "CMAES",

    # Optimisation: Diagnostics
    "check_gradient",
    "convergence_rate",
    "compare_convergence",
    "constraint_violation",
    "compare_iterations",
    "FunctionEvaluationCounter",
    "analyse_initial_conditions",
    "analyse_hyperparameters",
    "check_numerical_stability",
    "compare_with_scipy",

    # Optimisation: Gradient-based
    "numerical_gradient",
    "numerical_hessian",
    "GradientDescent",
    "StochasticGradientDescent",
    "MiniBatchGradientDescent",
    "Momentum",
    "NesterovAcceleratedGradient",
    "Adagrad",
    "RMSProp",
    "Adam",
    "AdamW",
    "BFGS",
    "LBFGS",
    "LBFGSOptimiser",
    "ConjugateGradient",
    "NewtonMethod",
    "CoordinateDescent",

    # Optimisation: Stochastic
    "StochasticObjective",
    "GradientFunction",
    "StochasticApproximation",
    "SPSA",
    "NoisyStochasticGradientDescent",
    "SampleAverageApproximation",
    "ranking_and_selection",
    "ResponseSurfaceMethodology",
    "NoisyEvolutionaryOptimisation",
    "compare_with_common_random_numbers",
    "VarianceReducedGradient",
    "VarianceReducedStochasticGradientDescent",
    "RobustOptimisation",
    "OptimisationUnderUncertainty",
    "BayesianOptimisationOfSimulation",
]
