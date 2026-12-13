
"""
Derivative-free optimisation algorithms.

Provides optimisation methods that do not require objective
function derivatives.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .base import (
    Array,
    ObjectiveFunction,
    OptimisationConfig,
    OptimisationResult,
    Optimiser,
)


__all__ = [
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
]


# ---------------------------------------------------------------------
# Shared validation and result utilities
# ---------------------------------------------------------------------

def _positive_integer(value: int, name: str, minimum: int = 1) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _finite_scalar(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number.") from exc

    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")

    return result


def _validate_initial_point(x0: Array) -> Array:
    """Validate and copy an initial parameter vector."""
    try:
        x = np.asarray(x0, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("x0 must contain real numeric values.") from exc

    if x.ndim != 1 or x.size == 0:
        raise ValueError("x0 must be a non-empty 1D array.")

    if not np.all(np.isfinite(x)):
        raise ValueError("x0 must contain finite values.")

    return x.copy()


def _validate_bounds(
    bounds: tuple[Array, Array],
    dimension: int,
) -> tuple[Array, Array]:
    """Validate lower and upper optimisation bounds."""
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("bounds must contain lower and upper bounds.")

    try:
        lower = np.asarray(bounds[0], dtype=float)
        upper = np.asarray(bounds[1], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bounds must contain real numeric values.") from exc

    if lower.ndim == 0:
        lower = np.full(dimension, lower.item())

    if upper.ndim == 0:
        upper = np.full(dimension, upper.item())

    if lower.shape != (dimension,) or upper.shape != (dimension,):
        raise ValueError("Bounds must match the parameter dimension.")

    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("Bounds must be finite.")

    if np.any(lower >= upper):
        raise ValueError("Each lower bound must be below its upper bound.")

    return lower.copy(), upper.copy()


def _bounds_dimension(bounds: tuple[Array, Array]) -> int:
    """Infer dimension from vector bounds, or one from scalar bounds."""
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("bounds must contain lower and upper bounds.")

    lower = np.asarray(bounds[0], dtype=float)
    upper = np.asarray(bounds[1], dtype=float)

    if lower.ndim == 0 and upper.ndim == 0:
        return 1

    if lower.ndim != 1 or upper.shape != lower.shape or lower.size == 0:
        raise ValueError("Bounds must be matching non-empty vectors or scalars.")

    return int(lower.size)


def _evaluate_checked(objective: ObjectiveFunction, x: Array) -> float:
    """Evaluate an objective and reject invalid return values."""
    value = objective(np.asarray(x, dtype=float))

    if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value):
        raise ValueError("Objective must return a finite real scalar.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Objective must return a finite real scalar.") from exc

    if not np.isfinite(result):
        raise ValueError("Objective returned a non-finite value.")

    return result


def _make_result(
    x: Array,
    fun: float,
    iteration: int,
    converged: bool,
    history: list[float],
    message: str,
) -> OptimisationResult:
    """Create a standard optimisation result."""
    return OptimisationResult(
        x=np.asarray(x, dtype=float).copy(),
        fun=float(fun),
        iterations=int(iteration),
        converged=bool(converged),
        history=list(history),
        message=message,
    )


def _validate_bounded_initial(
    x0: Array | None,
    lower: Array,
    upper: Array,
) -> Array | None:
    if x0 is None:
        return None

    x = _validate_initial_point(x0)

    if x.shape != lower.shape:
        raise ValueError("x0 must match the bound dimensions.")

    if np.any(x < lower) or np.any(x > upper):
        raise ValueError("x0 must lie within bounds.")

    return x


# ---------------------------------------------------------------------
# Random Search
# ---------------------------------------------------------------------

class RandomSearch(Optimiser):
    """Randomly samples candidate solutions within specified bounds."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.bounds = bounds
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array | None = None) -> OptimisationResult:
        dimension = (
            len(_validate_initial_point(x0))
            if x0 is not None
            else _bounds_dimension(self.bounds)
        )
        lower, upper = _validate_bounds(self.bounds, dimension)
        initial = _validate_bounded_initial(x0, lower, upper)

        best_x = initial.copy() if initial is not None else None
        best_value = (
            _evaluate_checked(self.objective, initial)
            if initial is not None else float("inf")
        )
        history = []

        for _ in range(self.config.max_iterations):
            candidate = self.rng.uniform(lower, upper)
            value = self.evaluate(candidate)
            history.append(value)

            if value < best_value:
                best_x, best_value = candidate.copy(), value

        if best_x is None:
            raise RuntimeError("Random search did not evaluate any candidates.")

        return _make_result(
            best_x, best_value, self.config.max_iterations, False,
            history, "Random search completed.",
        )


# ---------------------------------------------------------------------
# Grid Search
# ---------------------------------------------------------------------

class GridSearch(Optimiser):
    """Evaluates a regular grid of candidate solutions."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        points_per_dimension: int = 10,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.points_per_dimension = _positive_integer(
            points_per_dimension, "points_per_dimension", 2
        )
        self.bounds = bounds

    def minimise(self, x0: Array | None = None) -> OptimisationResult:
        dimension = _bounds_dimension(self.bounds)
        lower, upper = _validate_bounds(self.bounds, dimension)

        axes = [
            np.linspace(lower[i], upper[i], self.points_per_dimension)
            for i in range(dimension)
        ]
        grids = np.meshgrid(*axes, indexing="ij")
        candidates = np.stack([grid.ravel() for grid in grids], axis=-1)

        best_x = None
        best_value = float("inf")
        history = []

        for candidate in candidates:
            value = self.evaluate(candidate)
            history.append(value)
            if value < best_value:
                best_x, best_value = candidate.copy(), value

        return _make_result(
            best_x, best_value, len(candidates), False,
            history, "Grid search completed.",
        )


# ---------------------------------------------------------------------
# Nelder-Mead
# ---------------------------------------------------------------------

class NelderMead(Optimiser):
    """Nelder-Mead simplex optimisation."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        alpha: float = 1.0,
        gamma: float = 2.0,
        rho: float = 0.5,
        sigma: float = 0.5,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        alpha = _finite_scalar(alpha, "alpha")
        gamma = _finite_scalar(gamma, "gamma")
        rho = _finite_scalar(rho, "rho")
        sigma = _finite_scalar(sigma, "sigma")

        if alpha <= 0 or gamma <= 1:
            raise ValueError("Invalid reflection or expansion coefficients.")
        if not 0 < rho < 1 or not 0 < sigma < 1:
            raise ValueError("Invalid contraction or shrink coefficients.")

        self.alpha, self.gamma = alpha, gamma
        self.rho, self.sigma = rho, sigma

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_initial_point(x0)
        dimension = len(x)

        simplex = [x.copy()]
        for i in range(dimension):
            point = x.copy()
            point[i] += 0.05 if point[i] == 0 else 0.05 * abs(point[i])
            simplex.append(point)

        simplex = np.asarray(simplex)
        values = np.asarray([self.evaluate(p) for p in simplex])
        history = []

        for iteration in range(self.config.max_iterations):
            order = np.argsort(values)
            simplex, values = simplex[order], values[order]
            history.append(float(values[0]))

            if np.std(values) <= self.config.tolerance:
                return _make_result(
                    simplex[0], values[0], iteration, True,
                    history, "Simplex convergence reached.",
                )

            centroid = np.mean(simplex[:-1], axis=0)
            worst = simplex[-1]

            reflected = centroid + self.alpha * (centroid - worst)
            reflected_value = self.evaluate(reflected)

            if values[0] <= reflected_value < values[-2]:
                simplex[-1] = reflected
                values[-1] = reflected_value

            elif reflected_value < values[0]:
                expanded = centroid + self.gamma * (reflected - centroid)
                expanded_value = self.evaluate(expanded)

                if expanded_value < reflected_value:
                    simplex[-1], values[-1] = expanded, expanded_value
                else:
                    simplex[-1], values[-1] = reflected, reflected_value

            elif reflected_value < values[-1]:
                # Outside contraction: reflected point is better than worst.
                contracted = centroid + self.rho * (reflected - centroid)
                contracted_value = self.evaluate(contracted)

                if contracted_value <= reflected_value:
                    simplex[-1], values[-1] = contracted, contracted_value
                else:
                    simplex[1:] = simplex[0] + self.sigma * (
                        simplex[1:] - simplex[0]
                    )
                    values[1:] = [
                        self.evaluate(point) for point in simplex[1:]
                    ]

            else:
                # Inside contraction: reflected point is no better than worst.
                contracted = centroid + self.rho * (worst - centroid)
                contracted_value = self.evaluate(contracted)

                if contracted_value < values[-1]:
                    simplex[-1], values[-1] = contracted, contracted_value
                else:
                    simplex[1:] = simplex[0] + self.sigma * (
                        simplex[1:] - simplex[0]
                    )
                    values[1:] = [
                        self.evaluate(point) for point in simplex[1:]
                    ]

        best_index = int(np.argmin(values))
        return _make_result(
            simplex[best_index], values[best_index],
            self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Simulated Annealing
# ---------------------------------------------------------------------

class SimulatedAnnealing(Optimiser):
    """Temperature-controlled stochastic optimisation."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        initial_temperature: float = 100.0,
        cooling_rate: float = 0.95,
        step_size: float = 0.1,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.initial_temperature = _finite_scalar(
            initial_temperature, "initial_temperature"
        )
        self.cooling_rate = _finite_scalar(cooling_rate, "cooling_rate")
        self.step_size = _finite_scalar(step_size, "step_size")

        if self.initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive.")
        if not 0 < self.cooling_rate < 1:
            raise ValueError("cooling_rate must be between 0 and 1.")
        if self.step_size <= 0:
            raise ValueError("step_size must be positive.")

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_initial_point(x0)
        current_value = self.evaluate(x)
        best_x, best_value = x.copy(), current_value
        temperature = self.initial_temperature
        history = [current_value]

        for iteration in range(self.config.max_iterations):
            candidate = x + self.rng.normal(
                scale=self.step_size, size=x.shape
            )
            candidate_value = self.evaluate(candidate)
            difference = candidate_value - current_value

            accept = difference < 0
            if not accept:
                probability = np.exp(
                    -min(difference / temperature, 745.0)
                )
                accept = self.rng.random() < probability

            if accept:
                x, current_value = candidate, candidate_value

            if current_value < best_value:
                best_x, best_value = x.copy(), current_value

            history.append(current_value)
            temperature *= self.cooling_rate

            if temperature <= self.config.tolerance:
                return _make_result(
                    best_x, best_value, iteration + 1, True,
                    history, "Temperature threshold reached.",
                )

        return _make_result(
            best_x, best_value, self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Differential Evolution
# ---------------------------------------------------------------------

class DifferentialEvolution(Optimiser):
    """Population-based Differential Evolution."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        population_size: int = 20,
        mutation: float = 0.8,
        crossover: float = 0.7,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.population_size = _positive_integer(
            population_size, "population_size", 4
        )
        self.mutation = _finite_scalar(mutation, "mutation")
        self.crossover = _finite_scalar(crossover, "crossover")

        if not 0 < self.mutation <= 2:
            raise ValueError("mutation must be in (0, 2].")
        if not 0 <= self.crossover <= 1:
            raise ValueError("crossover must be in [0, 1].")

        self.bounds = bounds
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array | None = None) -> OptimisationResult:
        dimension = _bounds_dimension(self.bounds)
        lower, upper = _validate_bounds(self.bounds, dimension)
        initial = _validate_bounded_initial(x0, lower, upper)

        population = self.rng.uniform(
            lower, upper, size=(self.population_size, dimension)
        )
        if initial is not None:
            population[0] = initial

        fitness = np.asarray([self.evaluate(p) for p in population])
        history = []

        for iteration in range(self.config.max_iterations):
            for i in range(self.population_size):
                choices = np.delete(np.arange(self.population_size), i)
                a, b, c = self.rng.choice(choices, size=3, replace=False)

                mutant = population[a] + self.mutation * (
                    population[b] - population[c]
                )
                mutant = np.clip(mutant, lower, upper)

                mask = self.rng.random(dimension) < self.crossover
                mask[self.rng.integers(dimension)] = True
                trial = np.where(mask, mutant, population[i])
                trial_value = self.evaluate(trial)

                if trial_value < fitness[i]:
                    population[i], fitness[i] = trial, trial_value

            best_index = int(np.argmin(fitness))
            history.append(float(fitness[best_index]))

            if np.std(fitness) <= self.config.tolerance:
                return _make_result(
                    population[best_index], fitness[best_index],
                    iteration + 1, True, history,
                    "Population convergence reached.",
                )

        best_index = int(np.argmin(fitness))
        return _make_result(
            population[best_index], fitness[best_index],
            self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Particle Swarm Optimisation
# ---------------------------------------------------------------------

class ParticleSwarmOptimisation(Optimiser):
    """Particle Swarm Optimisation."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        population_size: int = 30,
        inertia: float = 0.7,
        cognitive: float = 1.5,
        social: float = 1.5,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.population_size = _positive_integer(
            population_size, "population_size", 2
        )
        self.inertia = _finite_scalar(inertia, "inertia")
        self.cognitive = _finite_scalar(cognitive, "cognitive")
        self.social = _finite_scalar(social, "social")

        if min(self.inertia, self.cognitive, self.social) < 0:
            raise ValueError("PSO coefficients must be non-negative.")

        self.bounds = bounds
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array | None = None) -> OptimisationResult:
        dimension = _bounds_dimension(self.bounds)
        lower, upper = _validate_bounds(self.bounds, dimension)
        initial = _validate_bounded_initial(x0, lower, upper)

        positions = self.rng.uniform(
            lower, upper, size=(self.population_size, dimension)
        )
        if initial is not None:
            positions[0] = initial

        velocities = np.zeros_like(positions)
        personal_best = positions.copy()
        personal_values = np.asarray([
            self.evaluate(p) for p in positions
        ])

        global_index = int(np.argmin(personal_values))
        global_best = personal_best[global_index].copy()
        global_value = float(personal_values[global_index])
        history = []

        for iteration in range(self.config.max_iterations):
            r1 = self.rng.random(positions.shape)
            r2 = self.rng.random(positions.shape)

            velocities = (
                self.inertia * velocities
                + self.cognitive * r1 * (personal_best - positions)
                + self.social * r2 * (global_best - positions)
            )

            positions = np.clip(positions + velocities, lower, upper)

            for i in range(self.population_size):
                value = self.evaluate(positions[i])

                if value < personal_values[i]:
                    personal_best[i] = positions[i].copy()
                    personal_values[i] = value

                if value < global_value:
                    global_best = positions[i].copy()
                    global_value = value

            history.append(global_value)

            if np.std(personal_values) <= self.config.tolerance:
                return _make_result(
                    global_best, global_value, iteration + 1, True,
                    history, "Swarm convergence reached.",
                )

        return _make_result(
            global_best, global_value, self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Genetic Algorithm
# ---------------------------------------------------------------------

class GeneticAlgorithm(Optimiser):
    """Basic real-valued Genetic Algorithm."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        population_size: int = 30,
        mutation_rate: float = 0.1,
        mutation_scale: float = 0.1,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.population_size = _positive_integer(
            population_size, "population_size", 2
        )
        self.mutation_rate = _finite_scalar(
            mutation_rate, "mutation_rate"
        )
        self.mutation_scale = _finite_scalar(
            mutation_scale, "mutation_scale"
        )

        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0, 1].")
        if self.mutation_scale < 0:
            raise ValueError("mutation_scale must be non-negative.")

        self.bounds = bounds
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array | None = None) -> OptimisationResult:
        dimension = _bounds_dimension(self.bounds)
        lower, upper = _validate_bounds(self.bounds, dimension)
        initial = _validate_bounded_initial(x0, lower, upper)

        population = self.rng.uniform(
            lower, upper, size=(self.population_size, dimension)
        )
        if initial is not None:
            population[0] = initial

        history = []
        best_x = population[0].copy()
        best_value = float("inf")

        for iteration in range(self.config.max_iterations):
            fitness = np.asarray([self.evaluate(p) for p in population])
            best_index = int(np.argmin(fitness))
            generation_best = float(fitness[best_index])

            if generation_best < best_value:
                best_x = population[best_index].copy()
                best_value = generation_best

            history.append(best_value)
            new_population = [best_x.copy()]

            while len(new_population) < self.population_size:
                contestants = self.rng.integers(
                    self.population_size, size=3
                )
                parent_a = population[
                    contestants[np.argmin(fitness[contestants])]
                ]

                contestants = self.rng.integers(
                    self.population_size, size=3
                )
                parent_b = population[
                    contestants[np.argmin(fitness[contestants])]
                ]

                mixing = self.rng.random(dimension)
                child = mixing * parent_a + (1 - mixing) * parent_b

                mask = self.rng.random(dimension) < self.mutation_rate
                mutation = self.rng.normal(
                    scale=self.mutation_scale * (upper - lower),
                    size=dimension,
                )
                child = np.clip(child + mask * mutation, lower, upper)
                new_population.append(child)

            population = np.asarray(new_population)

            if len(history) > 1 and abs(
                history[-1] - history[-2]
            ) <= self.config.tolerance:
                return _make_result(
                    best_x, best_value, iteration + 1, True,
                    history, "Objective improvement tolerance reached.",
                )

        return _make_result(
            best_x, best_value, self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Powell's Method and scalar line search
# ---------------------------------------------------------------------

def minimize_scalar_along_direction(
    objective: ObjectiveFunction,
    x: Array,
    direction: Array,
    step: float = 1.0,
    iterations: int = 40,
) -> tuple[Array, float]:
    """Golden-section line search along a direction."""
    x = _validate_initial_point(x)
    direction = _validate_initial_point(direction)

    if direction.shape != x.shape:
        raise ValueError("Direction must match x shape.")
    if np.linalg.norm(direction) == 0:
        raise ValueError("Direction must be non-zero.")

    step = _finite_scalar(step, "step")
    if step <= 0:
        raise ValueError("step must be positive and finite.")

    iterations = _positive_integer(iterations, "iterations")

    lower, upper = -step, step
    ratio = (np.sqrt(5.0) - 1.0) / 2.0

    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)

    f_left = _evaluate_checked(objective, x + left * direction)
    f_right = _evaluate_checked(objective, x + right * direction)

    for _ in range(iterations):
        if f_left <= f_right:
            upper, right, f_right = right, left, f_left
            left = upper - ratio * (upper - lower)
            f_left = _evaluate_checked(objective, x + left * direction)
        else:
            lower, left, f_left = left, right, f_right
            right = lower + ratio * (upper - lower)
            f_right = _evaluate_checked(objective, x + right * direction)

    best_step = (lower + upper) / 2.0
    result = x + best_step * direction
    result_value = _evaluate_checked(objective, result)

    # Reuse the best already evaluated point if it is better.
    if f_left < result_value:
        result, result_value = x + left * direction, f_left
    if f_right < result_value:
        result, result_value = x + right * direction, f_right

    return result.copy(), float(result_value)


class PowellMethod(Optimiser):
    """Powell's derivative-free direction-set method."""

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_initial_point(x0)
        dimension = len(x)
        directions = np.eye(dimension)
        history = []

        current_value = self.evaluate(x)

        for iteration in range(self.config.max_iterations):
            previous_value = current_value

            for direction in directions:
                x, current_value = minimize_scalar_along_direction(
                    self.objective, x, direction
                )

            history.append(current_value)

            if abs(previous_value - current_value) <= self.config.tolerance:
                return _make_result(
                    x, current_value, iteration + 1, True,
                    history, "Objective improvement tolerance reached.",
                )

        return _make_result(
            x, current_value, self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Pattern Search
# ---------------------------------------------------------------------

class PatternSearch(Optimiser):
    """Pattern Search derivative-free optimisation."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        step_size: float = 1.0,
        reduction: float = 0.5,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.step_size = _finite_scalar(step_size, "step_size")
        self.reduction = _finite_scalar(reduction, "reduction")

        if self.step_size <= 0:
            raise ValueError("step_size must be positive.")
        if not 0 < self.reduction < 1:
            raise ValueError("reduction must be between 0 and 1.")

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_initial_point(x0)
        step = self.step_size
        best_value = self.evaluate(x)
        history = [best_value]

        for iteration in range(self.config.max_iterations):
            improved = False

            for i in range(len(x)):
                for sign in (-1, 1):
                    candidate = x.copy()
                    candidate[i] += sign * step
                    value = self.evaluate(candidate)

                    if value < best_value:
                        x, best_value = candidate, value
                        improved = True

            history.append(best_value)

            if not improved:
                step *= self.reduction

            if step <= self.config.tolerance:
                return _make_result(
                    x, best_value, iteration + 1, True,
                    history, "Search step tolerance reached.",
                )

        return _make_result(
            x, best_value, self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Hooke-Jeeves Search
# ---------------------------------------------------------------------

class HookeJeeves(Optimiser):
    """Hooke-Jeeves pattern search."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        step_size: float = 0.5,
        reduction: float = 0.5,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.step_size = _finite_scalar(step_size, "step_size")
        self.reduction = _finite_scalar(reduction, "reduction")

        if self.step_size <= 0:
            raise ValueError("step_size must be positive.")
        if not 0 < self.reduction < 1:
            raise ValueError("reduction must be between 0 and 1.")

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_initial_point(x0)
        step = self.step_size
        best_value = self.evaluate(x)
        history = [best_value]

        for iteration in range(self.config.max_iterations):
            candidate = x.copy()
            candidate_value = best_value

            # Exploratory moves.
            for i in range(len(x)):
                for sign in (-1, 1):
                    trial = candidate.copy()
                    trial[i] += sign * step
                    trial_value = self.evaluate(trial)

                    if trial_value < candidate_value:
                        candidate, candidate_value = trial, trial_value

            if candidate_value < best_value:
                pattern = candidate + (candidate - x)
                pattern_value = self.evaluate(pattern)

                if pattern_value < candidate_value:
                    x, best_value = pattern, pattern_value
                else:
                    x, best_value = candidate, candidate_value
            else:
                step *= self.reduction

            history.append(best_value)

            if step <= self.config.tolerance:
                return _make_result(
                    x, best_value, iteration + 1, True,
                    history, "Search step tolerance reached.",
                )

        return _make_result(
            x, best_value, self.config.max_iterations, False,
            history, "Maximum iterations reached.",
        )


# ---------------------------------------------------------------------
# Bayesian Optimisation
# ---------------------------------------------------------------------

class BayesianOptimisation(Optimiser):
    """NumPy-only Gaussian Process Bayesian optimisation."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        initial_points: int = 5,
        candidate_count: int = 1000,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.initial_points = _positive_integer(
            initial_points, "initial_points"
        )
        self.candidate_count = _positive_integer(
            candidate_count, "candidate_count"
        )
        self.bounds = bounds
        self.rng = np.random.default_rng(self.config.seed)

    @staticmethod
    def _matern_kernel(x1: Array, x2: Array) -> Array:
        """Calculate a Matérn 5/2 covariance matrix."""
        differences = x1[:, None, :] - x2[None, :, :]
        distances = np.sqrt(np.sum(differences**2, axis=2))
        scaled = np.sqrt(5.0) * distances

        return (
            1.0 + scaled + (5.0 / 3.0) * distances**2
        ) * np.exp(-scaled)

    def _predict(
        self,
        training_points: Array,
        training_values: Array,
        prediction_points: Array,
    ) -> tuple[Array, Array]:
        """Predict Gaussian Process mean and standard deviation."""
        value_mean = float(np.mean(training_values))
        value_scale = float(np.std(training_values))
        if value_scale < 1e-12:
            value_scale = 1.0

        normalised = (training_values - value_mean) / value_scale
        covariance = self._matern_kernel(training_points, training_points)

        noise = 1e-8
        identity = np.eye(len(training_points))
        cholesky = None

        # Escalating jitter handles near-singular covariance matrices.
        for multiplier in (1.0, 10.0, 100.0, 1000.0):
            try:
                cholesky = np.linalg.cholesky(
                    covariance + noise * multiplier * identity
                )
                break
            except np.linalg.LinAlgError:
                continue

        if cholesky is None:
            raise RuntimeError("Gaussian Process covariance decomposition failed.")

        intermediate = np.linalg.solve(cholesky, normalised)
        weights = np.linalg.solve(cholesky.T, intermediate)

        cross = self._matern_kernel(prediction_points, training_points)
        predicted_mean = cross @ weights
        projected = np.linalg.solve(cholesky, cross.T)

        variance = np.maximum(1.0 - np.sum(projected**2, axis=0), 0.0)
        predicted_mean = predicted_mean * value_scale + value_mean
        predicted_std = np.sqrt(variance) * value_scale

        return predicted_mean, predicted_std

    def minimise(self, x0: Array | None = None) -> OptimisationResult:
        dimension = _bounds_dimension(self.bounds)
        lower, upper = _validate_bounds(self.bounds, dimension)
        initial = _validate_bounded_initial(x0, lower, upper)

        candidates = self.rng.uniform(
            lower, upper, size=(self.initial_points, dimension)
        )
        if initial is not None:
            candidates[0] = initial

        values = np.asarray([self.evaluate(p) for p in candidates])
        history = list(values)

        scaled = (candidates - lower) / (upper - lower)

        for _ in range(self.config.max_iterations):
            search_points = self.rng.uniform(
                0.0, 1.0, size=(self.candidate_count, dimension)
            )
            mean, std = self._predict(scaled, values, search_points)
            acquisition = mean - 2.0 * std
            next_scaled = search_points[int(np.argmin(acquisition))]
            next_point = lower + next_scaled * (upper - lower)
            next_value = self.evaluate(next_point)

            candidates = np.vstack((candidates, next_point))
            scaled = np.vstack((scaled, next_scaled))
            values = np.append(values, next_value)
            history.append(float(next_value))

        best_index = int(np.argmin(values))
        return _make_result(
            candidates[best_index], values[best_index],
            self.config.max_iterations, False,
            history, "Bayesian optimisation completed.",
        )


# ---------------------------------------------------------------------
# CMA-ES
# ---------------------------------------------------------------------

class CMAES(Optimiser):
    """
    Covariance Matrix Adaptation Evolution Strategy.

    NumPy-only implementation with covariance and step-size safeguards.
    """

    def minimise(self, x0: Array) -> OptimisationResult:
        mean = _validate_initial_point(x0)
        dimension = len(mean)

        population_size = 4 + int(3 * np.log(dimension))
        parent_count = population_size // 2

        weights = np.log(parent_count + 0.5) - np.log(
            np.arange(1, parent_count + 1)
        )
        weights /= np.sum(weights)
        effective_count = 1.0 / np.sum(weights**2)

        c_sigma = (effective_count + 2.0) / (
            dimension + effective_count + 5.0
        )
        d_sigma = (
            1.0
            + 2.0 * max(
                0.0,
                np.sqrt((effective_count - 1.0) / (dimension + 1.0)) - 1.0,
            )
            + c_sigma
        )
        c_c = (
            4.0 + effective_count / dimension
        ) / (
            dimension + 4.0 + 2.0 * effective_count / dimension
        )
        c1 = 2.0 / ((dimension + 1.3)**2 + effective_count)

        # The positive-part safeguard prevents negative covariance weights,
        # particularly in low dimensions.
        c_mu_raw = (
            2.0 * (effective_count - 2.0 + 1.0 / effective_count)
            / ((dimension + 2.0)**2 + effective_count)
        )
        c_mu = min(max(c_mu_raw, 0.0), 1.0 - c1)

        expected_norm = np.sqrt(dimension) * (
            1.0 - 1.0 / (4.0 * dimension)
            + 1.0 / (21.0 * dimension**2)
        )

        sigma = 0.5
        covariance = np.eye(dimension)
        path_sigma = np.zeros(dimension)
        path_c = np.zeros(dimension)

        rng = np.random.default_rng(self.config.seed)
        best_x = mean.copy()
        best_value = self.evaluate(best_x)
        history = [best_value]
        converged = False
        completed_iterations = 0

        for iteration in range(self.config.max_iterations):
            try:
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            except np.linalg.LinAlgError as exc:
                raise RuntimeError("CMA-ES covariance decomposition failed.") from exc

            if not np.all(np.isfinite(eigenvalues)):
                raise RuntimeError("CMA-ES covariance became non-finite.")

            eigenvalues = np.maximum(eigenvalues, 1e-20)
            standard_deviations = np.sqrt(eigenvalues)

            transform = (eigenvectors * standard_deviations) @ eigenvectors.T
            inverse_transform = (
                eigenvectors * (1.0 / standard_deviations)
            ) @ eigenvectors.T

            normal_samples = rng.normal(
                size=(population_size, dimension)
            )
            steps = normal_samples @ transform.T
            population = mean + sigma * steps

            fitness = np.asarray([self.evaluate(p) for p in population])
            order = np.argsort(fitness)
            population, steps, fitness = (
                population[order], steps[order], fitness[order]
            )

            if fitness[0] < best_value:
                best_value = float(fitness[0])
                best_x = population[0].copy()

            history.append(best_value)
            completed_iterations = iteration + 1

            old_mean = mean.copy()
            mean = np.sum(
                weights[:, None] * population[:parent_count], axis=0
            )
            mean_step = (mean - old_mean) / sigma

            path_sigma = (
                (1.0 - c_sigma) * path_sigma
                + np.sqrt(
                    c_sigma * (2.0 - c_sigma) * effective_count
                ) * (inverse_transform @ mean_step)
            )

            path_length = float(np.linalg.norm(path_sigma))
            normalisation = np.sqrt(
                max(1.0 - (1.0 - c_sigma)**(2.0 * (iteration + 1)), 1e-16)
            )
            h_sigma = (
                path_length / normalisation
                < (1.4 + 2.0 / (dimension + 1.0)) * expected_norm
            )

            path_c = (
                (1.0 - c_c) * path_c
                + float(h_sigma)
                * np.sqrt(c_c * (2.0 - c_c) * effective_count)
                * mean_step
            )

            rank_one = np.outer(path_c, path_c)
            rank_mu = np.zeros_like(covariance)

            for i in range(parent_count):
                rank_mu += weights[i] * np.outer(steps[i], steps[i])

            covariance = (
                (1.0 - c1 - c_mu) * covariance
                + c1 * (
                    rank_one
                    + (1.0 - float(h_sigma))
                    * c_c * (2.0 - c_c) * covariance
                )
                + c_mu * rank_mu
            )

            covariance = 0.5 * (covariance + covariance.T)

            if not np.all(np.isfinite(covariance)):
                raise RuntimeError("CMA-ES covariance became non-finite.")

            # Bound eigenvalues to retain a positive-definite search matrix.
            try:
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            except np.linalg.LinAlgError as exc:
                raise RuntimeError("CMA-ES covariance update failed.") from exc

            eigenvalues = np.clip(eigenvalues, 1e-20, 1e20)
            covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
            covariance = 0.5 * (covariance + covariance.T)

            exponent = (c_sigma / d_sigma) * (
                path_length / expected_norm - 1.0
            )
            exponent = float(np.clip(exponent, -50.0, 50.0))
            sigma *= np.exp(exponent)

            if not np.isfinite(sigma) or sigma <= 0:
                raise RuntimeError("CMA-ES step size became invalid.")

            if sigma * np.sqrt(float(np.max(eigenvalues))) <= self.config.tolerance:
                converged = True
                break

        message = (
            "CMA-ES convergence reached."
            if converged else "Maximum iterations reached."
        )

        return _make_result(
            best_x, best_value, completed_iterations,
            converged, history, message,
        )
