
"""
Shared foundations for optimisation algorithms.

This module provides common objective evaluation, configuration,
convergence criteria, result structures, and interfaces used by
the optimisation modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Any

import numpy as np
from numpy.typing import NDArray


# Type aliases
Array = NDArray[np.float64]
ObjectiveFunction = Callable[[Array], float]


# Objective Function Evaluation

def evaluate_objective(
    objective: ObjectiveFunction,
    x: Array,
) -> float:
    """
    Evaluate an objective function at a given point.

    Parameters
    ----------
    objective : ObjectiveFunction
        Function to be minimised.
    x : Array
        Input parameter vector.

    Returns
    -------
    float
        Objective function value.
    """

    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError("Input parameters must be a 1D array.")

    value = objective(x)

    if not np.isscalar(value):
        raise ValueError("Objective function must return a scalar.")

    value = float(value)

    if not np.isfinite(value):
        raise ValueError("Objective function returned a non-finite value.")

    return value


# Optimisation Configuration

@dataclass
class OptimisationConfig:
    """
    Shared configuration for optimisation algorithms.
    """

    max_iterations: int = 1000
    tolerance: float = 1e-6
    learning_rate: float = 0.01
    seed: int | None = None

    def __post_init__(self) -> None:

        if (
            isinstance(self.max_iterations, bool)
            or not isinstance(self.max_iterations, int)
            or self.max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer.")

        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be positive and finite.")

        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")


# Convergence Criteria

@dataclass
class ConvergenceCriteria:
    """
    Defines conditions used to determine optimisation convergence.
    """

    tolerance: float = 1e-6
    patience: int = 10

    def __post_init__(self) -> None:

        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be positive and finite.")

        if (
            isinstance(self.patience, bool)
            or not isinstance(self.patience, int)
            or self.patience < 1
        ):
            raise ValueError("patience must be a positive integer.")

    def has_converged(
        self,
        previous_value: float,
        current_value: float,
    ) -> bool:
        """
        Check whether the objective value has stabilised.
        """

        return abs(current_value - previous_value) <= self.tolerance


# Optimisation Results

@dataclass
class OptimisationResult:
    """
    Standard result structure returned by optimisation algorithms.
    """

    x: Array
    fun: float
    iterations: int
    converged: bool

    message: str = ""
    history: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:

        self.x = np.asarray(self.x, dtype=float).copy()

        if self.x.ndim != 1:
            raise ValueError("Result parameters must be a 1D array.")

        if not np.all(np.isfinite(self.x)):
            raise ValueError("Result parameters must be finite.")

        if not np.isfinite(self.fun):
            raise ValueError("Objective result must be finite.")

        if (
            isinstance(self.iterations, bool)
            or not isinstance(self.iterations, int)
            or self.iterations < 0
        ):
            raise ValueError("iterations must be a non-negative integer.")

        self.fun = float(self.fun)


# Common Optimisation Interface

class Optimiser(ABC):
    """
    Abstract base class for optimisation algorithms.

    Individual algorithms should implement the minimise method.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        config: OptimisationConfig | None = None,
    ) -> None:

        if not callable(objective):
            raise TypeError("objective must be callable.")

        self.objective = objective
        self.config = config or OptimisationConfig()

    @abstractmethod
    def minimise(
        self,
        x0: Array,
    ) -> OptimisationResult:
        """
        Minimise the objective function from an initial point.
        """
        raise NotImplementedError

    def evaluate(self, x: Array) -> float:
        """
        Evaluate the configured objective function.
        """

        return evaluate_objective(self.objective, x)
