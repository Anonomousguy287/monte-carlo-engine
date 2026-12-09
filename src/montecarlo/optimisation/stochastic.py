
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import (
    Array,
    OptimisationConfig,
    OptimisationResult,
    Optimiser,
)


# Types

StochasticObjective = Callable[[Array, np.random.Generator], float]
GradientFunction = Callable[[Array], Array]


# Shared helper functions

def _validate_samples(
    samples: int,
) -> None:
    if samples <= 0:
        raise ValueError("samples must be positive.")


def _evaluate_samples(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
    samples: int,
) -> Array:
    """
    Evaluate a stochastic objective repeatedly.
    """

    _validate_samples(samples)

    values = np.asarray(
        [objective(x, rng) for _ in range(samples)],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            "Stochastic objective returned non-finite values."
        )

    return values


def _mean_objective(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
    samples: int,
) -> float:
    """
    Estimate the expected objective value using repeated samples.
    """

    values = _evaluate_samples(
        objective,
        x,
        rng,
        samples,
    )

    return float(np.mean(values))


def _numerical_gradient(
    objective: Callable[[Array], float],
    x: Array,
    step: float = 1e-5,
) -> Array:
    """
    Estimate a gradient using central finite differences.
    """

    if step <= 0:
        raise ValueError("step must be positive.")

    gradient = np.zeros_like(x, dtype=float)

    for i in range(len(x)):
        forward = x.copy()
        backward = x.copy()

        forward[i] += step
        backward[i] -= step

        gradient[i] = (
            objective(forward) - objective(backward)
        ) / (2.0 * step)

    return gradient


def _make_result(
    x: Array,
    fun: float,
    iterations: int,
    converged: bool,
    message: str,
    history: list[float],
    metadata: dict | None = None,
) -> OptimisationResult:
    return OptimisationResult(
        x=np.asarray(x, dtype=float).copy(),
        fun=float(fun),
        iterations=int(iterations),
        converged=bool(converged),
        message=message,
        history=history,
        metadata=metadata or {},
    )


# Stochastic Approximation

class StochasticApproximation(Optimiser):
    """
    Stochastic approximation using noisy gradient estimates.

    The update is:

        x(k+1) = x(k) - a(k) * gradient_estimate

    The objective is assumed to return a noisy observation.
    """

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        samples_per_iteration: int = 1,
        decay: float = 0.6,
    ):
        super().__init__(objective, config)

        _validate_samples(samples_per_iteration)

        if not 0.5 < decay <= 1.0:
            raise ValueError(
                "decay must be greater than 0.5 and at most 1."
            )

        self.samples_per_iteration = samples_per_iteration
        self.decay = decay
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = np.asarray(x0, dtype=float).copy()

        history = []

        previous_value = None
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):

            def estimated_objective(point: Array) -> float:
                return _mean_objective(
                    self.objective,
                    point,
                    self.rng,
                    self.samples_per_iteration,
                )

            gradient = _numerical_gradient(
                estimated_objective,
                x,
            )

            learning_rate = (
                self.config.learning_rate
                / (iteration ** self.decay)
            )

            x -= learning_rate * gradient

            current_value = estimated_objective(x)
            history.append(current_value)

            if previous_value is not None:
                if abs(current_value - previous_value) < self.config.tolerance:
                    converged = True
                    break

            previous_value = current_value

        return _make_result(
            x,
            history[-1],
            iteration,
            converged,
            "Converged." if converged else "Maximum iterations reached.",
            history,
        )


# Simultaneous Perturbation Stochastic Approximation (SPSA)

class SPSA(Optimiser):
    """
    Simultaneous Perturbation Stochastic Approximation.

    Estimates the gradient using only two objective evaluations
    per iteration, regardless of the number of dimensions.
    """

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        a: float = 0.1,
        c: float = 0.1,
        alpha: float = 0.602,
        gamma: float = 0.101,
        stability_constant: float = 10.0,
    ):
        super().__init__(objective, config)

        if a <= 0 or c <= 0:
            raise ValueError("a and c must be positive.")

        if alpha <= 0 or gamma <= 0:
            raise ValueError("alpha and gamma must be positive.")

        if stability_constant < 0:
            raise ValueError(
                "stability_constant cannot be negative."
            )

        self.a = a
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.stability_constant = stability_constant

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = np.asarray(x0, dtype=float).copy()

        history = []
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):

            ak = self.a / (
                (iteration + self.stability_constant) ** self.alpha
            )

            ck = self.c / (iteration ** self.gamma)

            # Random perturbation vector containing -1 and +1.
            delta = self.rng.choice(
                [-1.0, 1.0],
                size=x.shape,
            )

            y_plus = self.objective(
                x + ck * delta,
                self.rng,
            )

            y_minus = self.objective(
                x - ck * delta,
                self.rng,
            )

            if not (
                np.isfinite(y_plus)
                and np.isfinite(y_minus)
            ):
                raise FloatingPointError(
                    "SPSA objective returned non-finite values."
                )

            gradient = (
                (y_plus - y_minus)
                / (2.0 * ck * delta)
            )

            x -= ak * gradient

            current_value = _mean_objective(
                self.objective,
                x,
                self.rng,
                1,
            )

            history.append(current_value)

            if len(history) > 1:
                if abs(history[-1] - history[-2]) < self.config.tolerance:
                    converged = True
                    break

        return _make_result(
            x,
            history[-1],
            iteration,
            converged,
            "Converged." if converged else "Maximum iterations reached.",
            history,
        )


# Stochastic Gradient Descent with noisy objectives

class NoisyStochasticGradientDescent(Optimiser):
    """
    Stochastic gradient descent where gradients are estimated
    from noisy objective observations.

    This implementation uses common random numbers for the
    positive and negative finite-difference evaluations.
    """

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        samples_per_gradient: int = 5,
        gradient_step: float = 1e-5,
    ):
        super().__init__(objective, config)

        _validate_samples(samples_per_gradient)

        if gradient_step <= 0:
            raise ValueError("gradient_step must be positive.")

        self.samples_per_gradient = samples_per_gradient
        self.gradient_step = gradient_step

        self.rng = np.random.default_rng(self.config.seed)

    def _estimate_gradient(self, x: Array) -> Array:
        gradient = np.zeros_like(x, dtype=float)

        # Re-use the same random seeds for each pair of evaluations.
        seeds = self.rng.integers(
            0,
            np.iinfo(np.int64).max,
            size=self.samples_per_gradient,
        )

        for i in range(len(x)):
            forward = x.copy()
            backward = x.copy()

            forward[i] += self.gradient_step
            backward[i] -= self.gradient_step

            differences = []

            for seed in seeds:
                rng_forward = np.random.default_rng(int(seed))
                rng_backward = np.random.default_rng(int(seed))

                f_forward = self.objective(
                    forward,
                    rng_forward,
                )

                f_backward = self.objective(
                    backward,
                    rng_backward,
                )

                differences.append(
                    f_forward - f_backward
                )

            gradient[i] = (
                np.mean(differences)
                / (2.0 * self.gradient_step)
            )

        return gradient

    def minimise(self, x0: Array) -> OptimisationResult:
        x = np.asarray(x0, dtype=float).copy()

        history = []
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):

            gradient = self._estimate_gradient(x)

            x -= self.config.learning_rate * gradient

            current_value = _mean_objective(
                self.objective,
                x,
                self.rng,
                self.samples_per_gradient,
            )

            history.append(current_value)

            if len(history) > 1:
                if abs(history[-1] - history[-2]) < self.config.tolerance:
                    converged = True
                    break

        return _make_result(
            x,
            history[-1],
            iteration,
            converged,
            "Converged." if converged else "Maximum iterations reached.",
            history,
        )


# Sample Average Approximation (SAA)

class SampleAverageApproximation(Optimiser):
    """
    Sample Average Approximation.

    Creates a fixed collection of random scenarios and minimises
    the average objective over those scenarios.

    The stochastic objective must accept a random number generator.
    """

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        sample_count: int = 100,
        finite_difference_step: float = 1e-5,
    ):
        super().__init__(objective, config)

        _validate_samples(sample_count)

        if finite_difference_step <= 0:
            raise ValueError(
                "finite_difference_step must be positive."
            )

        self.sample_count = sample_count
        self.finite_difference_step = finite_difference_step

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = np.asarray(x0, dtype=float).copy()

        # Generate a fixed set of random seeds for the scenarios.
        scenario_seeds = self.rng.integers(
            0,
            np.iinfo(np.int64).max,
            size=self.sample_count,
        )

        def sample_average(point: Array) -> float:
            values = []

            for seed in scenario_seeds:
                scenario_rng = np.random.default_rng(int(seed))

                values.append(
                    self.objective(point, scenario_rng)
                )

            values = np.asarray(values, dtype=float)

            if not np.all(np.isfinite(values)):
                raise FloatingPointError(
                    "SAA objective returned non-finite values."
                )

            return float(np.mean(values))

        history = []
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):

            gradient = _numerical_gradient(
                sample_average,
                x,
                self.finite_difference_step,
            )

            x -= self.config.learning_rate * gradient

            current_value = sample_average(x)
            history.append(current_value)

            if len(history) > 1:
                if abs(history[-1] - history[-2]) < self.config.tolerance:
                    converged = True
                    break

        return _make_result(
            x,
            history[-1],
            iteration,
            converged,
            "Converged." if converged else "Maximum iterations reached.",
            history,
            {
                "sample_count": self.sample_count,
                "scenario_seeds": scenario_seeds.tolist(),
            },
        )


# Ranking and Selection

def ranking_and_selection(
    candidates: Sequence[Array],
    objective: StochasticObjective,
    samples_per_candidate: int = 100,
    seed: int | None = None,
) -> dict:
    """
    Compare candidate solutions using repeated stochastic evaluations.

    The candidate with the lowest estimated mean objective is selected.
    """

    _validate_samples(samples_per_candidate)

    rng = np.random.default_rng(seed)

    means = []
    standard_deviations = []
    sample_results = []

    for candidate in candidates:
        values = _evaluate_samples(
            objective,
            np.asarray(candidate, dtype=float),
            rng,
            samples_per_candidate,
        )

        means.append(float(np.mean(values)))

        standard_deviations.append(
            float(np.std(values, ddof=1))
            if samples_per_candidate > 1
            else 0.0
        )

        sample_results.append(values.tolist())

    best_index = int(np.argmin(means))

    return {
        "best_candidate_index": best_index,
        "best_candidate": np.asarray(
            candidates[best_index],
            dtype=float,
        ).copy(),
        "estimated_mean": means[best_index],
        "means": means,
        "standard_deviations": standard_deviations,
        "samples": sample_results,
    }


# Response Surface Methodology

class ResponseSurfaceMethodology:
    """
    Fit a quadratic response surface using least squares.

    The model includes:
        - An intercept
        - Linear terms
        - Squared terms
        - Pairwise interaction terms

    This is a simple polynomial approximation, not a complete
    experimental-design framework.
    """

    def __init__(self):
        self.coefficients = None
        self.dimension = None

    @staticmethod
    def _design_matrix(X: Array) -> Array:
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        rows, dimensions = X.shape

        columns = [
            np.ones(rows),
        ]

        # Linear terms.
        for i in range(dimensions):
            columns.append(X[:, i])

        # Squared terms.
        for i in range(dimensions):
            columns.append(X[:, i] ** 2)

        # Interaction terms.
        for i in range(dimensions):
            for j in range(i + 1, dimensions):
                columns.append(X[:, i] * X[:, j])

        return np.column_stack(columns)

    def fit(
        self,
        X: Array,
        y: Array,
    ) -> ResponseSurfaceMethodology:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("Invalid input dimensions.")

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of observations."
            )

        if not (
            np.all(np.isfinite(X))
            and np.all(np.isfinite(y))
        ):
            raise ValueError("Training data must be finite.")

        design = self._design_matrix(X)

        self.coefficients, *_ = np.linalg.lstsq(
            design,
            y,
            rcond=None,
        )

        self.dimension = X.shape[1]

        return self

    def predict(self, X: Array) -> Array:
        if self.coefficients is None:
            raise RuntimeError(
                "The response surface must be fitted first."
            )

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.shape[1] != self.dimension:
            raise ValueError(
                "Input dimension does not match fitted model."
            )

        return self._design_matrix(X) @ self.coefficients


# Evolutionary optimisation with noisy fitness

class NoisyEvolutionaryOptimisation(Optimiser):
    """
    A simple evolutionary optimiser for noisy objective functions.

    Each generation:
        1. Evaluates candidate solutions repeatedly.
        2. Selects the best candidates.
        3. Creates offspring through mutation.
        4. Repeats until convergence or iteration limit.
    """

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        population_size: int = 20,
        elite_fraction: float = 0.25,
        mutation_scale: float = 0.1,
        samples_per_candidate: int = 5,
    ):
        super().__init__(objective, config)

        if population_size < 2:
            raise ValueError(
                "population_size must be at least 2."
            )

        if not 0 < elite_fraction < 1:
            raise ValueError(
                "elite_fraction must be between 0 and 1."
            )

        if mutation_scale <= 0:
            raise ValueError(
                "mutation_scale must be positive."
            )

        _validate_samples(samples_per_candidate)

        self.population_size = population_size
        self.elite_fraction = elite_fraction
        self.mutation_scale = mutation_scale
        self.samples_per_candidate = samples_per_candidate

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x0 = np.asarray(x0, dtype=float)

        population = (
            x0
            + self.rng.normal(
                size=(self.population_size, len(x0))
            ) * self.mutation_scale
        )

        history = []
        converged = False

        elite_count = max(
            1,
            int(self.population_size * self.elite_fraction),
        )

        for iteration in range(1, self.config.max_iterations + 1):

            scores = np.asarray([
                _mean_objective(
                    self.objective,
                    candidate,
                    self.rng,
                    self.samples_per_candidate,
                )
                for candidate in population
            ])

            best_index = int(np.argmin(scores))
            best_score = float(scores[best_index])
            history.append(best_score)

            if len(history) > 1:
                if abs(history[-1] - history[-2]) < self.config.tolerance:
                    converged = True
                    break

            elite_indices = np.argsort(scores)[:elite_count]
            elite = population[elite_indices]

            next_population = [elite[0].copy()]

            while len(next_population) < self.population_size:
                parent_index = self.rng.integers(len(elite))
                parent = elite[parent_index]

                offspring = (
                    parent
                    + self.rng.normal(
                        size=len(x0)
                    ) * self.mutation_scale
                )

                next_population.append(offspring)

            population = np.asarray(next_population)

        best_index = int(np.argmin(scores))
        best_point = population[best_index].copy()

        # Re-evaluate the final candidate to obtain a fresh estimate.
        final_value = _mean_objective(
            self.objective,
            best_point,
            self.rng,
            self.samples_per_candidate,
        )

        return _make_result(
            best_point,
            final_value,
            iteration,
            converged,
            "Converged." if converged else "Maximum iterations reached.",
            history,
            {
                "population_size": self.population_size,
                "samples_per_candidate": self.samples_per_candidate,
            },
        )


# Common Random Numbers

def compare_with_common_random_numbers(
    objective: StochasticObjective,
    candidate_a: Array,
    candidate_b: Array,
    samples: int = 100,
    seed: int | None = None,
) -> dict:
    """
    Compare two candidates using identical random scenarios.

    This can reduce the variance of the estimated difference
    between two candidate solutions.
    """

    _validate_samples(samples)

    rng = np.random.default_rng(seed)

    differences = []
    values_a = []
    values_b = []

    for _ in range(samples):
        scenario_seed = int(
            rng.integers(
                0,
                np.iinfo(np.int64).max,
            )
        )

        rng_a = np.random.default_rng(scenario_seed)
        rng_b = np.random.default_rng(scenario_seed)

        value_a = float(objective(candidate_a, rng_a))
        value_b = float(objective(candidate_b, rng_b))

        values_a.append(value_a)
        values_b.append(value_b)

        differences.append(value_a - value_b)

    differences = np.asarray(differences, dtype=float)

    return {
        "mean_a": float(np.mean(values_a)),
        "mean_b": float(np.mean(values_b)),
        "mean_difference": float(np.mean(differences)),
        "difference_standard_deviation": float(
            np.std(differences, ddof=1)
        ) if samples > 1 else 0.0,
        "samples": samples,
    }


# Variance-reduced stochastic optimisation

class VarianceReducedGradient:
    """
    Basic control-variate gradient estimator.

    Combines a noisy gradient estimate with a reference gradient.

    The reference gradient should be evaluated at a reference point
    using the same underlying random scenarios where possible.
    """

    @staticmethod
    def estimate(
        current_gradient: Array,
        reference_gradient: Array,
        reference_gradient_at_current: Array,
    ) -> Array:
        current_gradient = np.asarray(
            current_gradient,
            dtype=float,
        )

        reference_gradient = np.asarray(
            reference_gradient,
            dtype=float,
        )

        reference_gradient_at_current = np.asarray(
            reference_gradient_at_current,
            dtype=float,
        )

        if not (
            current_gradient.shape
            == reference_gradient.shape
            == reference_gradient_at_current.shape
        ):
            raise ValueError(
                "All gradient arrays must have the same shape."
            )

        return (
            current_gradient
            - reference_gradient_at_current
            + reference_gradient
        )


# Robust optimisation

class RobustOptimisation(Optimiser):
    """
    Optimise against a risk-sensitive objective.

    Supports:
        - Mean objective
        - Mean plus a standard-deviation penalty

    The latter discourages solutions with highly variable outcomes.
    """

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        samples: int = 100,
        risk_weight: float = 0.0,
    ):
        super().__init__(objective, config)

        _validate_samples(samples)

        if risk_weight < 0:
            raise ValueError(
                "risk_weight cannot be negative."
            )

        self.samples = samples
        self.risk_weight = risk_weight

        self.rng = np.random.default_rng(self.config.seed)

    def evaluate_risk(
        self,
        x: Array,
    ) -> dict:
        values = _evaluate_samples(
            self.objective,
            x,
            self.rng,
            self.samples,
        )

        mean = float(np.mean(values))

        standard_deviation = float(
            np.std(values, ddof=1)
        ) if self.samples > 1 else 0.0

        risk_adjusted_value = (
            mean
            + self.risk_weight * standard_deviation
        )

        return {
            "mean": mean,
            "standard_deviation": standard_deviation,
            "risk_adjusted_value": risk_adjusted_value,
        }

    def minimise(self, x0: Array) -> OptimisationResult:
        x = np.asarray(x0, dtype=float).copy()

        history = []
        converged = False

        def risk_objective(point: Array) -> float:
            return self.evaluate_risk(point)[
                "risk_adjusted_value"
            ]

        for iteration in range(1, self.config.max_iterations + 1):

            gradient = _numerical_gradient(
                risk_objective,
                x,
            )

            x -= self.config.learning_rate * gradient

            evaluation = self.evaluate_risk(x)

            current_value = evaluation[
                "risk_adjusted_value"
            ]

            history.append(current_value)

            if len(history) > 1:
                if abs(history[-1] - history[-2]) < self.config.tolerance:
                    converged = True
                    break

        final_evaluation = self.evaluate_risk(x)

        return _make_result(
            x,
            final_evaluation["risk_adjusted_value"],
            iteration,
            converged,
            "Converged." if converged else "Maximum iterations reached.",
            history,
            final_evaluation,
        )


# Optimisation under uncertainty

class OptimisationUnderUncertainty(Optimiser):
    """
    Optimise the expected objective while accounting for
    uncertainty in the input scenarios.

    A scenario generator creates random scenarios.
    The objective evaluates a candidate under one scenario.
    """

    def __init__(
        self,
        objective: Callable[[Array, object], float],
        scenario_generator: Callable[
            [np.random.Generator], object
        ],
        config: OptimisationConfig | None = None,
        scenario_count: int = 100,
        risk_weight: float = 0.0,
    ):
        super().__init__(objective, config)

        _validate_samples(scenario_count)

        if risk_weight < 0:
            raise ValueError(
                "risk_weight cannot be negative."
            )

        self.scenario_generator = scenario_generator
        self.scenario_count = scenario_count
        self.risk_weight = risk_weight

        self.rng = np.random.default_rng(self.config.seed)

    def evaluate_scenarios(
        self,
        x: Array,
        scenarios: Sequence[object],
    ) -> dict:
        values = np.asarray(
            [
                self.objective(x, scenario)
                for scenario in scenarios
            ],
            dtype=float,
        )

        if not np.all(np.isfinite(values)):
            raise FloatingPointError(
                "Scenario evaluation returned non-finite values."
            )

        mean = float(np.mean(values))

        standard_deviation = float(
            np.std(values, ddof=1)
        ) if len(values) > 1 else 0.0

        return {
            "mean": mean,
            "standard_deviation": standard_deviation,
            "risk_adjusted_value": (
                mean + self.risk_weight * standard_deviation
            ),
        }

    def minimise(self, x0: Array) -> OptimisationResult:
        x = np.asarray(x0, dtype=float).copy()

        # Fixed scenarios make the optimisation objective
        # consistent throughout this run.
        scenarios = [
            self.scenario_generator(self.rng)
            for _ in range(self.scenario_count)
        ]

        def scenario_objective(point: Array) -> float:
            return self.evaluate_scenarios(
                point,
                scenarios,
            )["risk_adjusted_value"]

        history = []
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):

            gradient = _numerical_gradient(
                scenario_objective,
                x,
            )

            x -= self.config.learning_rate * gradient

            current_value = scenario_objective(x)
            history.append(current_value)

            if len(history) > 1:
                if abs(history[-1] - history[-2]) < self.config.tolerance:
                    converged = True
                    break

        final_evaluation = self.evaluate_scenarios(
            x,
            scenarios,
        )

        return _make_result(
            x,
            final_evaluation["risk_adjusted_value"],
            iteration,
            converged,
            "Converged." if converged else "Maximum iterations reached.",
            history,
            {
                "scenario_count": self.scenario_count,
                **final_evaluation,
            },
        )
