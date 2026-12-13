
"""
Shared foundations for optimisation algorithms.

This module provides common objective evaluation, configuration,
convergence criteria, result structures, and interfaces used by
the optimisation modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]
ObjectiveFunction = Callable[[Array], float]


def _validate_real_scalar(value: Any, name: str) -> float:
    """Convert a finite real scalar to float."""
    if not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a finite real scalar.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar.") from exc

    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar.")

    return result


def _validate_positive_integer(value: Any, name: str) -> int:
    """Validate a positive integer, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")

    return int(value)


def evaluate_objective(
    objective: ObjectiveFunction,
    x: Array,
) -> float:
    """Evaluate an objective function at a given point."""
    if not callable(objective):
        raise TypeError("objective must be callable.")

    values = np.asarray(x)

    if np.iscomplexobj(values):
        raise ValueError("Input parameters must contain real values.")

    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Input parameters must be numeric.") from exc

    if values.ndim != 1:
        raise ValueError("Input parameters must be a 1D array.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Input parameters must be finite.")

    value = objective(values)

    if not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError("Objective function must return a real scalar.")

    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Objective function must return a real scalar.") from exc

    if not np.isfinite(value):
        raise ValueError("Objective function returned a non-finite value.")

    return value


@dataclass
class OptimisationConfig:
    """Shared configuration for optimisation algorithms."""

    max_iterations: int = 1000
    tolerance: float = 1e-6
    learning_rate: float = 0.01
    seed: int | None = None

    def __post_init__(self) -> None:
        self.max_iterations = _validate_positive_integer(
            self.max_iterations,
            "max_iterations",
        )

        self.tolerance = _validate_real_scalar(
            self.tolerance,
            "tolerance",
        )
        if self.tolerance <= 0:
            raise ValueError("tolerance must be positive and finite.")

        self.learning_rate = _validate_real_scalar(
            self.learning_rate,
            "learning_rate",
        )
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")

        if self.seed is not None:
            if (
                isinstance(self.seed, bool)
                or not isinstance(self.seed, Integral)
                or self.seed < 0
            ):
                raise ValueError("seed must be a non-negative integer or None.")
            self.seed = int(self.seed)


@dataclass
class ConvergenceCriteria:
    """Conditions used to determine optimisation convergence."""

    tolerance: float = 1e-6
    patience: int = 10
    _stable_iterations: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.tolerance = _validate_real_scalar(
            self.tolerance,
            "tolerance",
        )
        if self.tolerance <= 0:
            raise ValueError("tolerance must be positive and finite.")

        self.patience = _validate_positive_integer(
            self.patience,
            "patience",
        )

    def has_converged(
        self,
        previous_value: float,
        current_value: float,
    ) -> bool:
        """Check whether consecutive objective values are sufficiently close."""
        previous = _validate_real_scalar(previous_value, "previous_value")
        current = _validate_real_scalar(current_value, "current_value")

        return abs(current - previous) <= self.tolerance

    def update(
        self,
        previous_value: float,
        current_value: float,
    ) -> bool:
        """Track consecutive stable iterations and apply the patience rule."""
        if self.has_converged(previous_value, current_value):
            self._stable_iterations += 1
        else:
            self._stable_iterations = 0

        return self._stable_iterations >= self.patience

    def reset(self) -> None:
        """Reset the consecutive stable-iteration counter."""
        self._stable_iterations = 0


@dataclass
class OptimisationResult:
    """Standard result structure returned by optimisation algorithms."""

    x: Array
    fun: float
    iterations: int
    converged: bool

    message: str = ""
    history: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = np.asarray(self.x)

        if np.iscomplexobj(values):
            raise ValueError("Result parameters must contain real values.")

        try:
            values = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Result parameters must be numeric.") from exc

        if values.ndim != 1:
            raise ValueError("Result parameters must be a 1D array.")

        if not np.all(np.isfinite(values)):
            raise ValueError("Result parameters must be finite.")

        self.x = values.copy()
        self.fun = _validate_real_scalar(self.fun, "Objective result")

        if (
            isinstance(self.iterations, bool)
            or not isinstance(self.iterations, Integral)
            or self.iterations < 0
        ):
            raise ValueError("iterations must be a non-negative integer.")

        self.iterations = int(self.iterations)

        if not isinstance(self.converged, (bool, np.bool_)):
            raise ValueError("converged must be a boolean.")

        self.converged = bool(self.converged)

        if not isinstance(self.message, str):
            raise TypeError("message must be a string.")

        if not isinstance(self.history, list):
            raise TypeError("history must be a list.")

        self.history = [
            _validate_real_scalar(value, "history entry")
            for value in self.history
        ]

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")


class Optimiser(ABC):
    """Abstract base class for optimisation algorithms."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        config: OptimisationConfig | None = None,
    ) -> None:
        if not callable(objective):
            raise TypeError("objective must be callable.")

        if config is not None and not isinstance(config, OptimisationConfig):
            raise TypeError("config must be an OptimisationConfig or None.")

        self.objective = objective
        self.config = config if config is not None else OptimisationConfig()

    @abstractmethod
    def minimise(
        self,
        x0: Array,
    ) -> OptimisationResult:
        """Minimise the objective function from an initial point."""
        raise NotImplementedError

    def evaluate(self, x: Array) -> float:
        """Evaluate the configured objective function."""
        return evaluate_objective(self.objective, x)
