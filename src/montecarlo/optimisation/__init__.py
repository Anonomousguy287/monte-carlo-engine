"""Optimisation modules"""

from .base import (
    Array,
    ObjectiveFunction,
    evaluate_objective,
    OptimisationConfig,
    ConvergenceCriteria,
    OptimisationResult,
    Optimiser,
)

from .constrained import (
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
)

from .derivative_free import (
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
)

from .diagnostics import (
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
)

from .gradient_based import (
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
)

from .stochastic import (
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

__all__ = [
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