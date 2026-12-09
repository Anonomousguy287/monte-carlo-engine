
"""
Derivative-free optimisation algorithms.

Provides optimisation methods that do not require objective
function derivatives.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray

from .base import (
    Array,
    ObjectiveFunction,
    OptimisationConfig,
    OptimisationResult,
    Optimiser,
)


# Shared Utilities

def _validate_initial_point(x0: Array) -> Array:
    """Validate and copy an initial parameter vector."""

    x = np.asarray(x0, dtype=float)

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

    lower = np.asarray(bounds[0], dtype=float)
    upper = np.asarray(bounds[1], dtype=float)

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

    return lower, upper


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
        x=x,
        fun=fun,
        iterations=iteration,
        converged=converged,
        history=history,
        message=message,
    )


# Random Search

class RandomSearch(Optimiser):
    """
    Randomly samples candidate solutions within specified bounds.
    """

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

        if x0 is None:
            lower, upper = self.bounds
            lower = np.asarray(lower, dtype=float)
            upper = np.asarray(upper, dtype=float)

            if lower.ndim != 1 or upper.shape != lower.shape:
                raise ValueError("Bounds must be matching 1D arrays.")

            dimension = len(lower)
        else:
            dimension = len(_validate_initial_point(x0))

        lower, upper = _validate_bounds(self.bounds, dimension)

        best_x = None
        best_value = float("inf")
        history = []

        for iteration in range(self.config.max_iterations):

            candidate = self.rng.uniform(lower, upper)
            value = self.evaluate(candidate)

            history.append(value)

            if value < best_value:
                best_x = candidate.copy()
                best_value = value

        return _make_result(
            best_x,
            best_value,
            self.config.max_iterations,
            False,
            history,
            "Random search completed.",
        )


# Grid Search

class GridSearch(Optimiser):
    """
    Evaluates a regular grid of candidate solutions.

    points_per_dimension controls the number of points
    evaluated along each parameter dimension.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        points_per_dimension: int = 10,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if (
            isinstance(points_per_dimension, bool)
            or not isinstance(points_per_dimension, int)
            or points_per_dimension < 2
        ):
            raise ValueError("points_per_dimension must be an integer >= 2.")

        self.bounds = bounds
        self.points_per_dimension = points_per_dimension

    def minimise(self, x0: Array | None = None) -> OptimisationResult:

        lower = np.asarray(self.bounds[0], dtype=float)
        upper = np.asarray(self.bounds[1], dtype=float)

        if lower.ndim != 1 or upper.shape != lower.shape:
            raise ValueError("Bounds must be matching 1D arrays.")

        lower, upper = _validate_bounds(self.bounds, len(lower))

        axes = [
            np.linspace(
                lower[i],
                upper[i],
                self.points_per_dimension,
            )
            for i in range(len(lower))
        ]

        grids = np.meshgrid(*axes, indexing="ij")
        candidates = np.stack(
            [grid.ravel() for grid in grids],
            axis=-1,
        )

        best_x = None
        best_value = float("inf")
        history = []

        for candidate in candidates:

            value = self.evaluate(candidate)
            history.append(value)

            if value < best_value:
                best_x = candidate.copy()
                best_value = value

        return _make_result(
            best_x,
            best_value,
            len(candidates),
            False,
            history,
            "Grid search completed.",
        )


# Nelder-Mead

class NelderMead(Optimiser):
    """
    Nelder-Mead simplex optimisation.
    """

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

        self.alpha = alpha
        self.gamma = gamma
        self.rho = rho
        self.sigma = sigma

        if alpha <= 0 or gamma <= 1:
            raise ValueError("Invalid reflection or expansion coefficients.")

        if not 0 < rho < 1 or not 0 < sigma < 1:
            raise ValueError("Invalid contraction or shrink coefficients.")

    def minimise(self, x0: Array) -> OptimisationResult:

        x = _validate_initial_point(x0)
        dimension = len(x)

        simplex = [x.copy()]

        for i in range(dimension):
            point = x.copy()
            point[i] += 0.05 if point[i] == 0 else 0.05 * abs(point[i])
            simplex.append(point)

        simplex = np.array(simplex)
        history = []

        for iteration in range(self.config.max_iterations):

            values = np.array([
                self.evaluate(point)
                for point in simplex
            ])

            order = np.argsort(values)
            simplex = simplex[order]
            values = values[order]

            history.append(float(values[0]))

            if np.std(values) <= self.config.tolerance:
                return _make_result(
                    simplex[0],
                    values[0],
                    iteration,
                    True,
                    history,
                    "Simplex convergence reached.",
                )

            centroid = np.mean(simplex[:-1], axis=0)
            worst = simplex[-1]

            reflected = centroid + self.alpha * (centroid - worst)
            reflected_value = self.evaluate(reflected)

            if values[0] <= reflected_value < values[-2]:
                simplex[-1] = reflected

            elif reflected_value < values[0]:

                expanded = centroid + self.gamma * (reflected - centroid)

                if self.evaluate(expanded) < reflected_value:
                    simplex[-1] = expanded
                else:
                    simplex[-1] = reflected

            else:

                contracted = centroid + self.rho * (worst - centroid)

                if self.evaluate(contracted) < values[-1]:
                    simplex[-1] = contracted

                else:
                    simplex[1:] = (
                        simplex[0]
                        + self.sigma * (simplex[1:] - simplex[0])
                    )

        best_index = np.argmin([
            self.evaluate(point) for point in simplex
        ])

        best_x = simplex[best_index]
        best_value = self.evaluate(best_x)

        return _make_result(
            best_x,
            best_value,
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


# Simulated Annealing

class SimulatedAnnealing(Optimiser):
    """
    Simulated Annealing optimisation.

    Uses a temperature-controlled acceptance probability
    to occasionally accept worse solutions.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        initial_temperature: float = 100.0,
        cooling_rate: float = 0.95,
        step_size: float = 0.1,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if not np.isfinite(initial_temperature) or initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive.")

        if not 0 < cooling_rate < 1:
            raise ValueError("cooling_rate must be between 0 and 1.")

        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be positive.")

        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.step_size = step_size
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:

        x = _validate_initial_point(x0)
        current_value = self.evaluate(x)

        best_x = x.copy()
        best_value = current_value

        temperature = self.initial_temperature
        history = [current_value]

        for iteration in range(self.config.max_iterations):

            candidate = x + self.rng.normal(
                scale=self.step_size,
                size=x.shape,
            )

            candidate_value = self.evaluate(candidate)
            difference = candidate_value - current_value

            if difference < 0 or self.rng.random() < np.exp(
                -difference / temperature
            ):
                x = candidate
                current_value = candidate_value

            if current_value < best_value:
                best_x = x.copy()
                best_value = current_value

            history.append(current_value)
            temperature *= self.cooling_rate

            if temperature <= self.config.tolerance:
                return _make_result(
                    best_x,
                    best_value,
                    iteration + 1,
                    True,
                    history,
                    "Temperature threshold reached.",
                )

        return _make_result(
            best_x,
            best_value,
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


# Differential Evolution

class DifferentialEvolution(Optimiser):
    """
    Population-based Differential Evolution optimisation.
    """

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

        if population_size < 4:
            raise ValueError("population_size must be at least 4.")

        if not 0 < mutation <= 2:
            raise ValueError("mutation must be in (0, 2].")

        if not 0 <= crossover <= 1:
            raise ValueError("crossover must be in [0, 1].")

        self.bounds = bounds
        self.population_size = population_size
        self.mutation = mutation
        self.crossover = crossover

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array | None = None) -> OptimisationResult:

        lower = np.asarray(self.bounds[0], dtype=float)
        upper = np.asarray(self.bounds[1], dtype=float)

        if lower.ndim != 1 or upper.shape != lower.shape:
            raise ValueError("Bounds must be matching 1D arrays.")

        lower, upper = _validate_bounds(self.bounds, len(lower))

        dimension = len(lower)

        population = self.rng.uniform(
            lower,
            upper,
            size=(self.population_size, dimension),
        )

        if x0 is not None:
            initial = _validate_initial_point(x0)

            if initial.shape != (dimension,):
                raise ValueError("x0 must match the bound dimensions.")

            if np.any(initial < lower) or np.any(initial > upper):
                raise ValueError("x0 must lie within bounds.")

            population[0] = initial

        fitness = np.array([
            self.evaluate(individual)
            for individual in population
        ])

        history = []

        for iteration in range(self.config.max_iterations):

            for i in range(self.population_size):

                choices = np.delete(np.arange(self.population_size), i)

                a, b, c = self.rng.choice(
                    choices,
                    size=3,
                    replace=False,
                )

                mutant = (
                    population[a]
                    + self.mutation * (population[b] - population[c])
                )

                mutant = np.clip(mutant, lower, upper)

                mask = self.rng.random(dimension) < self.crossover
                mask[self.rng.integers(dimension)] = True

                trial = np.where(mask, mutant, population[i])
                trial_value = self.evaluate(trial)

                if trial_value < fitness[i]:
                    population[i] = trial
                    fitness[i] = trial_value

            best_index = np.argmin(fitness)
            history.append(float(fitness[best_index]))

            if np.std(fitness) <= self.config.tolerance:
                return _make_result(
                    population[best_index],
                    fitness[best_index],
                    iteration + 1,
                    True,
                    history,
                    "Population convergence reached.",
                )

        best_index = np.argmin(fitness)

        return _make_result(
            population[best_index],
            fitness[best_index],
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


# Particle Swarm Optimisation

class ParticleSwarmOptimisation(Optimiser):
    """
    Particle Swarm Optimisation (PSO).
    """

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

        if population_size < 2:
            raise ValueError("population_size must be at least 2.")

        if not np.all(np.isfinite([inertia, cognitive, social])):
            raise ValueError("PSO coefficients must be finite.")

        if inertia < 0 or cognitive < 0 or social < 0:
            raise ValueError("PSO coefficients must be non-negative.")

        self.bounds = bounds
        self.population_size = population_size
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array | None = None) -> OptimisationResult:

        lower = np.asarray(self.bounds[0], dtype=float)
        upper = np.asarray(self.bounds[1], dtype=float)

        if lower.ndim != 1 or upper.shape != lower.shape:
            raise ValueError("Bounds must be matching 1D arrays.")

        lower, upper = _validate_bounds(self.bounds, len(lower))

        dimension = len(lower)

        positions = self.rng.uniform(
            lower,
            upper,
            size=(self.population_size, dimension),
        )

        if x0 is not None:
            initial = _validate_initial_point(x0)

            if initial.shape != (dimension,):
                raise ValueError("x0 must match the bound dimensions.")

            if np.any(initial < lower) or np.any(initial > upper):
                raise ValueError("x0 must lie within bounds.")

            positions[0] = initial

        velocities = np.zeros_like(positions)

        personal_best = positions.copy()

        personal_values = np.array([
            self.evaluate(position)
            for position in positions
        ])

        global_index = np.argmin(personal_values)
        global_best = personal_best[global_index].copy()
        global_value = personal_values[global_index]

        history = []

        for iteration in range(self.config.max_iterations):

            r1 = self.rng.random(positions.shape)
            r2 = self.rng.random(positions.shape)

            velocities = (
                self.inertia * velocities
                + self.cognitive * r1 * (personal_best - positions)
                + self.social * r2 * (global_best - positions)
            )

            positions += velocities
            positions = np.clip(positions, lower, upper)

            for i in range(self.population_size):

                value = self.evaluate(positions[i])

                if value < personal_values[i]:
                    personal_best[i] = positions[i].copy()
                    personal_values[i] = value

                if value < global_value:
                    global_best = positions[i].copy()
                    global_value = value

            history.append(float(global_value))

            if np.std(personal_values) <= self.config.tolerance:
                return _make_result(
                    global_best,
                    global_value,
                    iteration + 1,
                    True,
                    history,
                    "Swarm convergence reached.",
                )

        return _make_result(
            global_best,
            global_value,
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


# Genetic Algorithm

class GeneticAlgorithm(Optimiser):
    """
    Basic real-valued Genetic Algorithm.

    Uses tournament selection, arithmetic crossover and
    Gaussian mutation.
    """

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

        if population_size < 2:
            raise ValueError("population_size must be at least 2.")

        if not 0 <= mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0, 1].")

        if not np.isfinite(mutation_scale) or mutation_scale < 0:
            raise ValueError("mutation_scale must be non-negative.")

        self.bounds = bounds
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale

        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array | None = None) -> OptimisationResult:

        lower = np.asarray(self.bounds[0], dtype=float)
        upper = np.asarray(self.bounds[1], dtype=float)

        if lower.ndim != 1 or upper.shape != lower.shape:
            raise ValueError("Bounds must be matching 1D arrays.")

        lower, upper = _validate_bounds(self.bounds, len(lower))

        dimension = len(lower)

        population = self.rng.uniform(
            lower,
            upper,
            size=(self.population_size, dimension),
        )

        if x0 is not None:
            initial = _validate_initial_point(x0)

            if initial.shape != (dimension,):
                raise ValueError("x0 must match the bound dimensions.")

            if np.any(initial < lower) or np.any(initial > upper):
                raise ValueError("x0 must lie within bounds.")

            population[0] = initial

        history = []

        for iteration in range(self.config.max_iterations):

            fitness = np.array([
                self.evaluate(individual)
                for individual in population
            ])

            best_index = np.argmin(fitness)
            best = population[best_index].copy()
            best_value = fitness[best_index]

            history.append(float(best_value))

            new_population = [best.copy()]

            while len(new_population) < self.population_size:

                contestants = self.rng.integers(
                    self.population_size,
                    size=3,
                )

                parent_a = population[
                    contestants[np.argmin(fitness[contestants])]
                ]

                contestants = self.rng.integers(
                    self.population_size,
                    size=3,
                )

                parent_b = population[
                    contestants[np.argmin(fitness[contestants])]
                ]

                mixing = self.rng.random(dimension)

                child = mixing * parent_a + (1 - mixing) * parent_b

                mutation_mask = self.rng.random(dimension) < self.mutation_rate

                mutation = self.rng.normal(
                    scale=self.mutation_scale * (upper - lower),
                    size=dimension,
                )

                child += mutation_mask * mutation
                child = np.clip(child, lower, upper)

                new_population.append(child)

            population = np.array(new_population)

            if len(history) > 1:
                if abs(history[-1] - history[-2]) <= self.config.tolerance:
                    return _make_result(
                        best,
                        best_value,
                        iteration + 1,
                        True,
                        history,
                        "Objective improvement tolerance reached.",
                    )

        fitness = np.array([
            self.evaluate(individual)
            for individual in population
        ])

        best_index = np.argmin(fitness)

        return _make_result(
            population[best_index],
            fitness[best_index],
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


# Powell's Method

class PowellMethod(Optimiser):
    """
    Powell's derivative-free direction-set method.

    Performs coordinate line searches without requiring gradients.
    """

    def minimise(self, x0: Array) -> OptimisationResult:

        x = _validate_initial_point(x0)
        dimension = len(x)

        directions = np.eye(dimension)
        history = []

        for iteration in range(self.config.max_iterations):

            previous_value = self.evaluate(x)

            for direction in directions:

                result = minimize_scalar_along_direction(
                    self.objective,
                    x,
                    direction,
                )

                x = result[0]

            current_value = self.evaluate(x)
            history.append(current_value)

            if abs(previous_value - current_value) <= self.config.tolerance:
                return _make_result(
                    x,
                    current_value,
                    iteration + 1,
                    True,
                    history,
                    "Objective improvement tolerance reached.",
                )

        return _make_result(
            x,
            self.evaluate(x),
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


def minimize_scalar_along_direction(
    objective: ObjectiveFunction,
    x: Array,
    direction: Array,
    step: float = 1.0,
    iterations: int = 40,
) -> tuple[Array, float]:
    """
    Golden-section line search along a direction.
    """

    direction = np.asarray(direction, dtype=float)

    if direction.shape != x.shape:
        raise ValueError("Direction must match x shape.")

    if not np.all(np.isfinite(direction)):
        raise ValueError("Direction must be finite.")

    if np.linalg.norm(direction) == 0:
        raise ValueError("Direction must be non-zero.")

    lower = -step
    upper = step

    ratio = (np.sqrt(5) - 1) / 2

    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)

    f_left = objective(x + left * direction)
    f_right = objective(x + right * direction)

    for _ in range(iterations):

        if f_left < f_right:

            upper = right
            right = left
            f_right = f_left

            left = upper - ratio * (upper - lower)
            f_left = objective(x + left * direction)

        else:

            lower = left
            left = right
            f_left = f_right

            right = lower + ratio * (upper - lower)
            f_right = objective(x + right * direction)

    best_step = (lower + upper) / 2
    result = x + best_step * direction

    return result, float(objective(result))


# Pattern Search

class PatternSearch(Optimiser):
    """
    Pattern Search derivative-free optimisation.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        step_size: float = 1.0,
        reduction: float = 0.5,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be positive.")

        if not 0 < reduction < 1:
            raise ValueError("reduction must be between 0 and 1.")

        self.step_size = step_size
        self.reduction = reduction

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
                        x = candidate
                        best_value = value
                        improved = True

            history.append(best_value)

            if not improved:
                step *= self.reduction

            if step <= self.config.tolerance:
                return _make_result(
                    x,
                    best_value,
                    iteration + 1,
                    True,
                    history,
                    "Search step tolerance reached.",
                )

        return _make_result(
            x,
            best_value,
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


# Hooke-Jeeves Search

class HookeJeeves(Optimiser):
    """
    Hooke-Jeeves pattern search.

    Alternates exploratory moves with pattern moves.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        step_size: float = 0.5,
        reduction: float = 0.5,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be positive.")

        if not 0 < reduction < 1:
            raise ValueError("reduction must be between 0 and 1.")

        self.step_size = step_size
        self.reduction = reduction

    def minimise(self, x0: Array) -> OptimisationResult:

        x = _validate_initial_point(x0)
        step = self.step_size

        best_value = self.evaluate(x)
        history = [best_value]

        for iteration in range(self.config.max_iterations):

            candidate = x.copy()

            for i in range(len(x)):

                for sign in (-1, 1):

                    trial = candidate.copy()
                    trial[i] += sign * step

                    if self.evaluate(trial) < self.evaluate(candidate):
                        candidate = trial

            candidate_value = self.evaluate(candidate)

            if candidate_value < best_value:

                pattern = candidate + (candidate - x)

                if self.evaluate(pattern) < candidate_value:
                    x = pattern
                    best_value = self.evaluate(pattern)
                else:
                    x = candidate
                    best_value = candidate_value

            else:
                step *= self.reduction

            history.append(best_value)

            if step <= self.config.tolerance:
                return _make_result(
                    x,
                    best_value,
                    iteration + 1,
                    True,
                    history,
                    "Search step tolerance reached.",
                )

        return _make_result(
            x,
            best_value,
            self.config.max_iterations,
            False,
            history,
            "Maximum iterations reached.",
        )


# Bayesian Optimisation

# Bayesian Optimisation

class BayesianOptimisation(Optimiser):
    """
    Bayesian optimisation using a NumPy-only Gaussian Process.

    Uses a Matérn 5/2 kernel and a Lower Confidence Bound
    acquisition function.

    No scikit-learn dependency is required.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array],
        initial_points: int = 5,
        candidate_count: int = 1000,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if (
            isinstance(initial_points, bool)
            or not isinstance(initial_points, int)
            or initial_points < 1
        ):
            raise ValueError("initial_points must be an integer >= 1.")

        if (
            isinstance(candidate_count, bool)
            or not isinstance(candidate_count, int)
            or candidate_count < 1
        ):
            raise ValueError("candidate_count must be an integer >= 1.")

        self.bounds = bounds
        self.initial_points = initial_points
        self.candidate_count = candidate_count

        self.rng = np.random.default_rng(self.config.seed)

    @staticmethod
    def _matern_kernel(
        x1: Array,
        x2: Array,
    ) -> Array:
        """
        Calculate a Matérn 5/2 covariance matrix.

        Inputs are expected to be scaled to the range [0, 1].
        """

        differences = x1[:, np.newaxis, :] - x2[np.newaxis, :, :]
        distances = np.sqrt(np.sum(differences**2, axis=2))

        root_five_distance = np.sqrt(5.0) * distances

        return (
            1.0
            + root_five_distance
            + (5.0 / 3.0) * distances**2
        ) * np.exp(-root_five_distance)

    def _predict(
        self,
        training_points: Array,
        training_values: Array,
        prediction_points: Array,
    ) -> tuple[Array, Array]:
        """
        Fit the Gaussian Process and predict mean and standard deviation.

        The Cholesky decomposition is used to solve the covariance
        system without requiring an external optimisation library.
        """

        value_mean = float(np.mean(training_values))
        value_scale = float(np.std(training_values))

        if value_scale < 1e-12:
            value_scale = 1.0

        normalised_values = (
            training_values - value_mean
        ) / value_scale

        covariance = self._matern_kernel(
            training_points,
            training_points,
        )

        # Small diagonal term improves numerical stability.
        noise = 1e-8
        covariance += noise * np.eye(len(training_points))

        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "Gaussian Process covariance decomposition failed."
            ) from exc

        intermediate = np.linalg.solve(
            cholesky,
            normalised_values,
        )

        weights = np.linalg.solve(
            cholesky.T,
            intermediate,
        )

        cross_covariance = self._matern_kernel(
            prediction_points,
            training_points,
        )

        predicted_mean = cross_covariance @ weights

        projected = np.linalg.solve(
            cholesky,
            cross_covariance.T,
        )

        predicted_variance = (
            1.0 - np.sum(projected**2, axis=0)
        )

        predicted_variance = np.maximum(
            predicted_variance,
            0.0,
        )

        predicted_mean = (
            predicted_mean * value_scale + value_mean
        )

        predicted_std = (
            np.sqrt(predicted_variance) * value_scale
        )

        return predicted_mean, predicted_std

    def minimise(
        self,
        x0: Array | None = None,
    ) -> OptimisationResult:

        lower = np.asarray(self.bounds[0], dtype=float)
        upper = np.asarray(self.bounds[1], dtype=float)

        if lower.ndim != 1 or upper.shape != lower.shape:
            raise ValueError("Bounds must be matching 1D arrays.")

        lower, upper = _validate_bounds(
            self.bounds,
            len(lower),
        )

        dimension = len(lower)

        candidates = self.rng.uniform(
            lower,
            upper,
            size=(self.initial_points, dimension),
        )

        if x0 is not None:
            initial = _validate_initial_point(x0)

            if initial.shape != (dimension,):
                raise ValueError("x0 must match the bound dimensions.")

            if np.any(initial < lower) or np.any(initial > upper):
                raise ValueError("x0 must lie within bounds.")

            candidates[0] = initial

        values = np.array([
            self.evaluate(point)
            for point in candidates
        ])

        history = list(values)

        # Scale inputs to [0, 1] so different parameter ranges
        # do not distort the Gaussian Process distance calculation.
        scaled_candidates = (
            candidates - lower
        ) / (upper - lower)

        for iteration in range(self.config.max_iterations):

            search_points = self.rng.uniform(
                0.0,
                1.0,
                size=(self.candidate_count, dimension),
            )

            mean, std = self._predict(
                scaled_candidates,
                values,
                search_points,
            )

            # Lower Confidence Bound:
            # lower values favour promising areas,
            # while uncertainty encourages exploration.
            acquisition = mean - 2.0 * std

            next_scaled_point = search_points[
                np.argmin(acquisition)
            ]

            next_point = (
                lower
                + next_scaled_point * (upper - lower)
            )

            next_value = self.evaluate(next_point)

            candidates = np.vstack([
                candidates,
                next_point,
            ])

            scaled_candidates = np.vstack([
                scaled_candidates,
                next_scaled_point,
            ])

            values = np.append(values, next_value)
            history.append(float(next_value))

        best_index = int(np.argmin(values))

        return _make_result(
            candidates[best_index],
            float(values[best_index]),
            self.config.max_iterations,
            False,
            history,
            "Bayesian optimisation completed.",
        )


# CMA-ES

# CMA-ES

class CMAES(Optimiser):
    """
    Covariance Matrix Adaptation Evolution Strategy.

    NumPy-only implementation.

    Adapts the mean, step size and covariance matrix of a
    population of candidate solutions to search for a minimum.

    No external CMA-ES package is required.
    """

    def minimise(self, x0: Array) -> OptimisationResult:

        mean = _validate_initial_point(x0)
        dimension = len(mean)

        # Population size and number of selected parents.
        population_size = 4 + int(3 * np.log(dimension))
        parent_count = population_size // 2

        # Logarithmic recombination weights.
        weights = np.log(
            parent_count + 0.5
        ) - np.log(
            np.arange(1, parent_count + 1)
        )

        weights /= np.sum(weights)

        effective_parent_count = 1.0 / np.sum(weights**2)

        # Strategy adaptation parameters.
        c_sigma = (
            effective_parent_count + 2
        ) / (
            dimension + effective_parent_count + 5
        )

        d_sigma = (
            1.0
            + 2.0 * max(
                0.0,
                np.sqrt(
                    (effective_parent_count - 1)
                    / (dimension + 1)
                ) - 1.0,
            )
            + c_sigma
        )

        c_c = (
            4.0 + effective_parent_count / dimension
        ) / (
            dimension + 4.0
            + 2.0 * effective_parent_count / dimension
        )

        c1 = 2.0 / (
            (dimension + 1.3)**2 + effective_parent_count
        )

        c_mu = min(
            1.0 - c1,
            2.0 * (
                effective_parent_count - 2.0
                + 1.0 / effective_parent_count
            ) / (
                (dimension + 2.0)**2
                + effective_parent_count
            ),
        )

        # Expected length of a normally distributed random vector.
        expected_norm = (
            np.sqrt(dimension)
            * (
                1.0
                - 1.0 / (4.0 * dimension)
                + 1.0 / (21.0 * dimension**2)
            )
        )

        # Initial search distribution.
        sigma = 0.5
        covariance = np.eye(dimension)

        evolution_path_sigma = np.zeros(dimension)
        evolution_path_c = np.zeros(dimension)

        rng = np.random.default_rng(self.config.seed)

        best_x = mean.copy()
        best_value = self.evaluate(best_x)

        history = [best_value]

        converged = False
        completed_iterations = 0

        for iteration in range(self.config.max_iterations):

            # Decompose covariance into eigenvectors and eigenvalues.
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)

            # Prevent numerical problems from very small eigenvalues.
            eigenvalues = np.maximum(eigenvalues, 1e-20)

            standard_deviations = np.sqrt(eigenvalues)

            # Square root and inverse square root of covariance.
            transform = (
                eigenvectors
                * standard_deviations
            ) @ eigenvectors.T

            inverse_transform = (
                eigenvectors
                * (1.0 / standard_deviations)
            ) @ eigenvectors.T

            # Generate a population of candidate solutions.
            normal_samples = rng.normal(
                size=(population_size, dimension)
            )

            steps = normal_samples @ transform.T

            population = mean + sigma * steps

            fitness = np.array([
                self.evaluate(candidate)
                for candidate in population
            ])

            # Sort candidates from best to worst.
            order = np.argsort(fitness)

            population = population[order]
            steps = steps[order]
            fitness = fitness[order]

            # Preserve the best solution found so far.
            if fitness[0] < best_value:
                best_value = float(fitness[0])
                best_x = population[0].copy()

            history.append(best_value)
            completed_iterations = iteration + 1

            # Recombine the best candidates to update the mean.
            old_mean = mean.copy()

            mean = np.sum(
                weights[:, np.newaxis] * population[:parent_count],
                axis=0,
            )

            mean_step = (mean - old_mean) / sigma

            # Update the step-size evolution path.
            evolution_path_sigma = (
                (1.0 - c_sigma) * evolution_path_sigma
                + np.sqrt(
                    c_sigma
                    * (2.0 - c_sigma)
                    * effective_parent_count
                )
                * (inverse_transform @ mean_step)
            )

            path_length = np.linalg.norm(evolution_path_sigma)

            # Determine whether the covariance evolution path
            # should contribute fully to the covariance update.
            normalisation = np.sqrt(
                1.0 - (
                    1.0 - c_sigma
                ) ** (
                    2.0 * (iteration + 1)
                )
            )

            h_sigma = (
                path_length / normalisation
                < (
                    1.4
                    + 2.0 / (dimension + 1)
                ) * expected_norm
            )

            # Update the covariance evolution path.
            evolution_path_c = (
                (1.0 - c_c) * evolution_path_c
                + h_sigma
                * np.sqrt(
                    c_c
                    * (2.0 - c_c)
                    * effective_parent_count
                )
                * mean_step
            )

            # Rank-one covariance update.
            rank_one_update = np.outer(
                evolution_path_c,
                evolution_path_c,
            )

            # Rank-mu covariance update.
            rank_mu_update = np.zeros_like(covariance)

            for i in range(parent_count):
                rank_mu_update += (
                    weights[i]
                    * np.outer(steps[i], steps[i])
                )

            # Update covariance matrix.
            covariance = (
                (1.0 - c1 - c_mu) * covariance
                + c1 * (
                    rank_one_update
                    + (
                        1.0 - float(h_sigma)
                    ) * c_c * (2.0 - c_c) * covariance
                )
                + c_mu * rank_mu_update
            )

            # Remove small numerical asymmetries.
            covariance = (
                covariance + covariance.T
            ) / 2.0

            # Adapt the overall search step size.
            sigma *= np.exp(
                (c_sigma / d_sigma)
                * (
                    path_length / expected_norm - 1.0
                )
            )

            # Stop when the search distribution becomes sufficiently small.
            if (
                sigma * np.max(standard_deviations)
                <= self.config.tolerance
            ):
                converged = True
                break

        message = (
            "CMA-ES convergence reached."
            if converged
            else "Maximum iterations reached."
        )

        return _make_result(
            best_x,
            best_value,
            completed_iterations,
            converged,
            history,
            message,
        )