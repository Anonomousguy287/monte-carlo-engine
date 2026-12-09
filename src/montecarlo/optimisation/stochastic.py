from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import (
    Array,
    OptimisationConfig,
    OptimisationResult,
    Optimiser,
)


StochasticObjective = Callable[[Array, np.random.Generator], float]
GradientFunction = Callable[[Array], Array]


def _validate_samples(samples: int) -> None:
    if (
        isinstance(samples, bool)
        or not isinstance(samples, (int, np.integer))
        or samples <= 0
    ):
        raise ValueError("samples must be a positive integer.")


def _validate_point(x: Array) -> Array:
    x = np.asarray(x, dtype=float)

    if (
        x.ndim != 1
        or x.size == 0
        or not np.all(np.isfinite(x))
    ):
        raise ValueError(
            "x must be a non-empty finite one-dimensional array."
        )

    return x.copy()


def _validate_positive_finite(
    value: float,
    name: str,
) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")


def _validate_risk_weight(risk_weight: float) -> None:
    if not np.isfinite(risk_weight) or risk_weight < 0:
        raise ValueError(
            "risk_weight must be non-negative and finite."
        )


def _evaluate_stochastic_objective(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
) -> float:
    value = np.asarray(objective(x, rng), dtype=float)

    if value.ndim != 0 or not np.isfinite(value):
        raise FloatingPointError(
            "Stochastic objective must return a finite scalar."
        )

    return float(value)


def _evaluate_samples(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
    samples: int,
) -> Array:
    _validate_samples(samples)

    values = np.asarray(
        [
            _evaluate_stochastic_objective(objective, x, rng)
            for _ in range(samples)
        ],
        dtype=float,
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

    _validate_positive_finite(step, "step")
    x = _validate_point(x)

    gradient = np.zeros_like(x)

    for i in range(len(x)):
        forward = x.copy()
        backward = x.copy()

        forward[i] += step
        backward[i] -= step

        f_forward = np.asarray(objective(forward), dtype=float)
        f_backward = np.asarray(objective(backward), dtype=float)

        if (
            f_forward.ndim != 0
            or f_backward.ndim != 0
            or not np.isfinite(f_forward)
            or not np.isfinite(f_backward)
        ):
            raise FloatingPointError(
                "Objective must return finite scalar values."
            )

        gradient[i] = (
            float(f_forward) - float(f_backward)
        ) / (2.0 * step)

    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError(
            "Numerical gradient contains non-finite values."
        )

    return gradient


def _common_random_number_gradient(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
    samples: int,
    step: float = 1e-5,
) -> Array:
    """
    Estimate a stochastic gradient using common random numbers.

    The same random seeds are used for positive and negative
    perturbations to reduce the variance of the gradient estimate.
    """

    _validate_samples(samples)
    _validate_positive_finite(step, "step")
    x = _validate_point(x)

    seeds = rng.integers(
        0,
        np.iinfo(np.int64).max,
        size=samples,
    )

    gradient = np.zeros_like(x)

    for i in range(len(x)):
        forward = x.copy()
        backward = x.copy()

        forward[i] += step
        backward[i] -= step

        differences = []

        for seed in seeds:
            seed = int(seed)

            value_forward = _evaluate_stochastic_objective(
                objective,
                forward,
                np.random.default_rng(seed),
            )

            value_backward = _evaluate_stochastic_objective(
                objective,
                backward,
                np.random.default_rng(seed),
            )

            differences.append(
                value_forward - value_backward
            )

        gradient[i] = (
            np.mean(differences) / (2.0 * step)
        )

    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError(
            "Stochastic gradient contains non-finite values."
        )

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
        _validate_positive_finite(decay, "decay")

        if not 0.5 < decay <= 1.0:
            raise ValueError(
                "decay must be greater than 0.5 and at most 1."
            )

        self.samples_per_iteration = samples_per_iteration
        self.decay = decay
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)

        history = []
        previous_value = None
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):
            gradient = _common_random_number_gradient(
                self.objective,
                x,
                self.rng,
                self.samples_per_iteration,
            )

            learning_rate = (
                self.config.learning_rate
                / (iteration ** self.decay)
            )

            x -= learning_rate * gradient

            current_value = _mean_objective(
                self.objective,
                x,
                self.rng,
                self.samples_per_iteration,
            )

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

        for value, name in (
            (a, "a"),
            (c, "c"),
            (alpha, "alpha"),
            (gamma, "gamma"),
        ):
            _validate_positive_finite(value, name)

        if (
            not np.isfinite(stability_constant)
            or stability_constant < 0
        ):
            raise ValueError(
                "stability_constant must be non-negative and finite."
            )

        self.a = a
        self.c = c
        self.alpha = alpha
        self.gamma = gamma
        self.stability_constant = stability_constant

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)

        history = []
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):
            ak = self.a / (
                (iteration + self.stability_constant) ** self.alpha
            )

            ck = self.c / (iteration ** self.gamma)

            delta = self.rng.choice(
                [-1.0, 1.0],
                size=x.shape,
            )

            scenario_seed = int(
                self.rng.integers(
                    0,
                    np.iinfo(np.int64).max,
                )
            )

            y_plus = _evaluate_stochastic_objective(
                self.objective,
                x + ck * delta,
                np.random.default_rng(scenario_seed),
            )

            y_minus = _evaluate_stochastic_objective(
                self.objective,
                x - ck * delta,
                np.random.default_rng(scenario_seed),
            )

            gradient = (
                (y_plus - y_minus)
                / (2.0 * ck * delta)
            )

            if not np.all(np.isfinite(gradient)):
                raise FloatingPointError(
                    "SPSA gradient contains non-finite values."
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
        _validate_positive_finite(gradient_step, "gradient_step")

        self.samples_per_gradient = samples_per_gradient
        self.gradient_step = gradient_step

        self.rng = np.random.default_rng(self.config.seed)

    def _estimate_gradient(self, x: Array) -> Array:
        x = _validate_point(x)

        return _common_random_number_gradient(
            self.objective,
            x,
            self.rng,
            self.samples_per_gradient,
            self.gradient_step,
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)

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
        _validate_positive_finite(
            finite_difference_step,
            "finite_difference_step",
        )

        self.sample_count = sample_count
        self.finite_difference_step = finite_difference_step

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)

        scenario_seeds = self.rng.integers(
            0,
            np.iinfo(np.int64).max,
            size=self.sample_count,
        )

        def sample_average(point: Array) -> float:
            values = [
                _evaluate_stochastic_objective(
                    self.objective,
                    point,
                    np.random.default_rng(int(seed)),
                )
                for seed in scenario_seeds
            ]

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

    candidate_arrays = [
        _validate_point(candidate)
        for candidate in candidates
    ]

    if not candidate_arrays:
        raise ValueError("At least one candidate is required.")

    if any(
        candidate.shape != candidate_arrays[0].shape
        for candidate in candidate_arrays
    ):
        raise ValueError(
            "All candidates must have the same dimensions."
        )

    rng = np.random.default_rng(seed)

    means = []
    standard_deviations = []
    sample_results = []

    for candidate in candidate_arrays:
        values = _evaluate_samples(
            objective,
            candidate,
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
        "best_candidate": candidate_arrays[best_index].copy(),
        "estimated_mean": means[best_index],
        "means": means,
        "standard_deviations": standard_deviations,
        "samples": sample_results,
    }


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

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(
                "X must contain observations and at least one feature."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        rows, dimensions = X.shape

        columns = [np.ones(rows)]

        for i in range(dimensions):
            columns.append(X[:, i])

        for i in range(dimensions):
            columns.append(X[:, i] ** 2)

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

        if len(y) == 0:
            raise ValueError(
                "Training data must contain at least one observation."
            )

        if not (
            np.all(np.isfinite(X))
            and np.all(np.isfinite(y))
        ):
            raise ValueError("Training data must be finite.")

        design = self._design_matrix(X)

        coefficients, *_ = np.linalg.lstsq(
            design,
            y,
            rcond=None,
        )

        self.coefficients = coefficients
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

        if X.ndim != 2:
            raise ValueError(
                "X must be a one- or two-dimensional array."
            )

        if X.shape[1] != self.dimension:
            raise ValueError(
                "Input dimension does not match fitted model."
            )

        return self._design_matrix(X) @ self.coefficients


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

        if (
            isinstance(population_size, bool)
            or not isinstance(population_size, (int, np.integer))
            or population_size < 2
        ):
            raise ValueError(
                "population_size must be an integer of at least 2."
            )

        if (
            not np.isfinite(elite_fraction)
            or not 0 < elite_fraction < 1
        ):
            raise ValueError(
                "elite_fraction must be between 0 and 1."
            )

        _validate_positive_finite(mutation_scale, "mutation_scale")
        _validate_samples(samples_per_candidate)

        self.population_size = int(population_size)
        self.elite_fraction = elite_fraction
        self.mutation_scale = mutation_scale
        self.samples_per_candidate = samples_per_candidate

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x0 = _validate_point(x0)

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

        best_point = None
        best_score = float("inf")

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

            generation_best_index = int(np.argmin(scores))
            generation_best_score = float(
                scores[generation_best_index]
            )

            if generation_best_score < best_score:
                best_score = generation_best_score
                best_point = population[
                    generation_best_index
                ].copy()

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
                "best_generation_estimate": best_score,
            },
        )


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

    candidate_a = _validate_point(candidate_a)
    candidate_b = _validate_point(candidate_b)

    if candidate_a.shape != candidate_b.shape:
        raise ValueError(
            "Both candidates must have the same dimensions."
        )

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

        value_a = _evaluate_stochastic_objective(
            objective,
            candidate_a,
            rng_a,
        )

        value_b = _evaluate_stochastic_objective(
            objective,
            candidate_b,
            rng_b,
        )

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

        if not all(
            np.all(np.isfinite(gradient))
            for gradient in (
                current_gradient,
                reference_gradient,
                reference_gradient_at_current,
            )
        ):
            raise ValueError(
                "Gradient arrays must contain only finite values."
            )

        return (
            current_gradient
            - reference_gradient_at_current
            + reference_gradient
        )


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
        _validate_risk_weight(risk_weight)

        self.samples = samples
        self.risk_weight = risk_weight

        self.rng = np.random.default_rng(self.config.seed)

    def evaluate_risk(
        self,
        x: Array,
    ) -> dict:
        x = _validate_point(x)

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
        x = _validate_point(x0)

        history = []
        converged = False

        for iteration in range(1, self.config.max_iterations + 1):
            seeds = self.rng.integers(
                0,
                np.iinfo(np.int64).max,
                size=self.samples,
            )

            def risk_objective(point: Array) -> float:
                values = np.asarray([
                    _evaluate_stochastic_objective(
                        self.objective,
                        point,
                        np.random.default_rng(int(seed)),
                    )
                    for seed in seeds
                ])

                mean = float(np.mean(values))

                standard_deviation = (
                    float(np.std(values, ddof=1))
                    if self.samples > 1
                    else 0.0
                )

                return (
                    mean
                    + self.risk_weight * standard_deviation
                )

            gradient = _numerical_gradient(
                risk_objective,
                x,
            )

            x -= self.config.learning_rate * gradient

            current_value = risk_objective(x)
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
        _validate_risk_weight(risk_weight)

        self.scenario_generator = scenario_generator
        self.scenario_count = scenario_count
        self.risk_weight = risk_weight

        self.rng = np.random.default_rng(self.config.seed)

    def evaluate_scenarios(
        self,
        x: Array,
        scenarios: Sequence[object],
    ) -> dict:
        x = _validate_point(x)

        if len(scenarios) == 0:
            raise ValueError(
                "At least one scenario is required."
            )

        values = []

        for scenario in scenarios:
            value = np.asarray(
                self.objective(x, scenario),
                dtype=float,
            )

            if value.ndim != 0 or not np.isfinite(value):
                raise FloatingPointError(
                    "Scenario objective must return finite scalar values."
                )

            values.append(float(value))

        values = np.asarray(values, dtype=float)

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
        x = _validate_point(x0)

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