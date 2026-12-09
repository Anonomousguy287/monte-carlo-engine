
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

from .optimisation import(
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

    # Derivative Free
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

    # Gradient_Based
    numerical_gradient,
    GradientDescent,
    StochasticGradientDescent,
    MiniBatchGradientDescent,
    Momentum,
    NesterovAcceleratedGradient,
    Adagrad,
    RMSProp,
    Adam,
    AdamW,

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
    RobustOptimisation,
    OptimisationUnderUncertainty,
)




# Package version

__version__ = "0.1.0"


# Public API

__all__ = [
    # =========================================================================
    # Simulation API
    # =========================================================================

    # Core
    "SimulationConfig",
    "SimulationContext",
    "iter_batches",

    # Estimators
    "Estimate",
    "estimate_mean",
    "estimate_variance",
    "estimate_probability",
    "integrate",
    "integrate_box",
    "SequentialMean",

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
    "box_muller",
    "normal",
    "uniform",
    "exponential",
    "inverse_transform",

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
    "gelman_rubin",

    # Random Walks
    "time_grid",
    "discrete_random_walk",
    "brownian_motion",
    "geometric_brownian_motion",

    # Parallel
    "parallel_estimate_mean",

    # =========================================================================
    # Optimisation API
    # =========================================================================

    # Base
    "Array",
    "ObjectiveFunction",
    "evaluate_objective",
    "OptimisationConfig",
    "ConvergenceCriteria",
    "OptimisationResult",
    "Optimiser",

    # Constrained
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

    # Derivative Free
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

    # Diagnostics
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

    # Gradient Based
    "numerical_gradient",
    "GradientDescent",
    "StochasticGradientDescent",
    "MiniBatchGradientDescent",
    "Momentum",
    "NesterovAcceleratedGradient",
    "Adagrad",
    "RMSProp",
    "Adam",
    "AdamW",

    # Stochastic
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
    "RobustOptimisation",
    "OptimisationUnderUncertainty",
    
]
