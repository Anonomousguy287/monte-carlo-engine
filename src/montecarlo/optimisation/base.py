
"""Shared foundations for numerical optimisation algorithms.

This module defines common types, objective evaluation, optimiser
configuration, convergence criteria, optimisation results and the
abstract base class used by optimisation algorithms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]
"""Type alias for NumPy arrays containing 64-bit floating-point values."""

ObjectiveFunction = Callable[[Array], float]
"""Type alias for an objective function accepting an array and returning a float."""


def _validate_real_scalar(value: Any, name: str) -> float:
    """Validate and convert a finite real scalar to a Python float.

    Args:
        value: Value to validate. It must be scalar, real-valued and
            convertible to ``float``.
        name: Parameter name used in validation error messages.

    Returns:
        The validated value converted to a Python ``float``.

    Raises:
        ValueError: If the value is not a real scalar, cannot be converted
            to ``float`` or is not finite.

    Note:
        Complex values are rejected, including complex numbers with a
        zero imaginary component.
    """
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
    """Validate a positive integer, excluding boolean values.

    Args:
        value: Value that must be an integer greater than or equal to one.
        name: Parameter name used in validation error messages.

    Returns:
        The validated value converted to a Python ``int``.

    Raises:
        ValueError: If the value is a boolean, is not an integer or is
            less than one.

    Note:
        Integer types implementing ``numbers.Integral``, including
        NumPy integer types, are accepted.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")

    return int(value)


def evaluate_objective(
    objective: ObjectiveFunction,
    x: Array,
) -> float:
    """Evaluate an objective function at a candidate solution.

    The input is converted to a one-dimensional NumPy array of floating-point
    values before the objective function is called. Input values must be
    real and finite. The objective must return a finite real scalar.

    Args:
        objective: Callable objective function accepting a one-dimensional
            NumPy array and returning a scalar value.
        x: Candidate solution. Must be convertible to a one-dimensional
            array of finite real numeric values.

    Returns:
        The objective function result converted to a Python ``float``.

    Raises:
        TypeError: If ``objective`` is not callable.
        ValueError: If ``x`` contains complex, non-numeric or non-finite
            values, or is not one-dimensional.
        ValueError: If the objective returns a non-scalar, complex or
            non-numeric result.
        ValueError: If the objective returns a non-finite result.

    Note:
        Exceptions raised inside the objective function are not caught
        by this function and propagate to the caller.

    Example:
        >>> def sphere(x):
        ...     return np.sum(x ** 2)
        >>> evaluate_objective(sphere, np.array([1.0, 2.0]))
        5.0
    """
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
    """Shared configuration for optimisation algorithms.

    The configuration provides common iteration limits, numerical
    tolerances, learning-rate settings and random seed information.
    Individual optimiser implementations may use only the fields
    relevant to their algorithm.

    Attributes:
        max_iterations: Maximum number of iterations permitted.
            Must be a positive integer. Defaults to ``1000``.
        tolerance: Positive finite tolerance used by optimisation
            algorithms. Defaults to ``1e-6``.
        learning_rate: Positive finite learning-rate parameter.
            Defaults to ``0.01``.
        seed: Optional non-negative integer random seed. Defaults to
            ``None``, allowing the optimiser to determine its own
            random-state handling.

    Raises:
        ValueError: If ``max_iterations`` is not a positive integer.
        ValueError: If ``tolerance`` or ``learning_rate`` is not a
            positive finite real scalar.
        ValueError: If ``seed`` is neither ``None`` nor a non-negative
            integer.

    Example:
        >>> config = OptimisationConfig(
        ...     max_iterations=500,
        ...     tolerance=1e-8,
        ...     learning_rate=0.05,
        ...     seed=42,
        ... )
    """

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
    """Track whether consecutive objective values have stabilised.

    Convergence is determined by comparing the absolute difference
    between consecutive objective values with a specified tolerance.

    The ``update`` method additionally applies a patience rule: the
    difference must remain within tolerance for the configured number
    of consecutive updates before convergence is reported.

    Attributes:
        tolerance: Positive finite threshold for the absolute difference
            between consecutive objective values. Defaults to ``1e-6``.
        patience: Number of consecutive stable updates required by
            ``update``. Must be a positive integer. Defaults to ``10``.
        _stable_iterations: Internal counter of consecutive stable
            updates. Initialised to zero and excluded from the
            constructor and representation.

    Raises:
        ValueError: If ``tolerance`` is not a positive finite real scalar.
        ValueError: If ``patience`` is not a positive integer.

    Example:
        >>> criteria = ConvergenceCriteria(tolerance=1e-5, patience=3)
        >>> criteria.update(10.0, 10.000001)
        False
    """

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
        """Check whether two consecutive objective values are sufficiently close.

        This method compares the absolute difference between the supplied
        values and the configured tolerance. It does not modify the
        internal stable-iteration counter.

        Args:
            previous_value: Previous objective value. Must be a finite
                real scalar.
            current_value: Current objective value. Must be a finite
                real scalar.

        Returns:
            ``True`` if the absolute difference is less than or equal
            to ``tolerance``, otherwise ``False``.

        Raises:
            ValueError: If either value is not a finite real scalar.
        """
        previous = _validate_real_scalar(previous_value, "previous_value")
        current = _validate_real_scalar(current_value, "current_value")

        return abs(current - previous) <= self.tolerance

    def update(
        self,
        previous_value: float,
        current_value: float,
    ) -> bool:
        """Update the stability counter and apply the patience rule.

        If the objective values differ by no more than the configured
        tolerance, the consecutive stable-iteration counter is increased.
        Otherwise, the counter is reset to zero.

        Convergence is reported when the counter reaches or exceeds
        ``patience``.

        Args:
            previous_value: Previous objective value. Must be a finite
                real scalar.
            current_value: Current objective value. Must be a finite
                real scalar.

        Returns:
            ``True`` if the required number of consecutive stable updates
            has been reached, otherwise ``False``.

        Raises:
            ValueError: If either value is not a finite real scalar.

        Note:
            The counter is stateful. Repeated calls to ``update`` affect
            subsequent convergence checks. Use ``reset`` to clear it.
        """
        if self.has_converged(previous_value, current_value):
            self._stable_iterations += 1
        else:
            self._stable_iterations = 0

        return self._stable_iterations >= self.patience

    def reset(self) -> None:
        """Reset the consecutive stable-iteration counter.

        After resetting, subsequent calls to ``update`` begin counting
        stable iterations from zero.
        """
        self._stable_iterations = 0


@dataclass
class OptimisationResult:
    """Store the result of an optimisation run.

    This data structure provides a consistent representation of the
    candidate solution, objective value, iteration count and convergence
    status returned by optimisation algorithms.

    The candidate solution is converted to a floating-point NumPy array
    and copied during initialisation.

    Attributes:
        x: One-dimensional array containing the candidate solution.
            Values must be real and finite.
        fun: Finite real scalar containing the objective value at the
            candidate solution.
        iterations: Non-negative integer representing the number of
            iterations performed.
        converged: Boolean indicating whether the optimiser reported
            convergence.
        message: Optional descriptive message associated with the result.
            Defaults to an empty string.
        history: List of finite real scalar objective values recorded
            during optimisation. Defaults to an empty list.
        metadata: Dictionary for additional algorithm-specific result
            information. Defaults to an empty dictionary.

    Raises:
        ValueError: If ``x`` contains complex, non-numeric or non-finite
            values, or is not one-dimensional.
        ValueError: If ``fun`` is not a finite real scalar.
        ValueError: If ``iterations`` is not a non-negative integer.
        ValueError: If ``converged`` is not a boolean.
        TypeError: If ``message`` is not a string.
        TypeError: If ``history`` is not a list.
        ValueError: If a history entry is not a finite real scalar.
        TypeError: If ``metadata`` is not a dictionary.

    Example:
        >>> result = OptimisationResult(
        ...     x=np.array([1.0, 2.0]),
        ...     fun=5.0,
        ...     iterations=25,
        ...     converged=True,
        ...     message="Converged successfully",
        ...     history=[8.0, 6.0, 5.0],
        ... )
    """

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
    """Abstract base class for numerical optimisation algorithms.

    This class defines the common interface shared by optimiser
    implementations. It stores an objective function and an optional
    shared configuration, and provides a validated objective-evaluation
    method.

    Subclasses must implement ``minimise`` to define their optimisation
    procedure.

    Args:
        objective: Callable objective function accepting a one-dimensional
            NumPy array and returning a scalar objective value.
        config: Optional shared optimisation configuration. If ``None``,
            a new ``OptimisationConfig`` instance is created using its
            default values.

    Attributes:
        objective: Objective function used by the optimiser.
        config: Configuration instance used by the optimiser.

    Raises:
        TypeError: If ``objective`` is not callable.
        TypeError: If ``config`` is neither an ``OptimisationConfig``
            instance nor ``None``.

    Note:
        A supplied configuration object is stored directly rather than
        copied. Changes to that object are therefore visible through
        the optimiser.

    Example:
        >>> class MyOptimiser(Optimiser):
        ...     def minimise(self, x0):
        ...         value = self.evaluate(x0)
        ...         return OptimisationResult(
        ...             x=x0,
        ...             fun=value,
        ...             iterations=0,
        ...             converged=False,
        ...         )
        >>> optimiser = MyOptimiser(lambda x: np.sum(x ** 2))
        >>> result = optimiser.minimise(np.array([1.0, 2.0]))
        >>> result.fun
        5.0
    """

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
        """Minimise the objective function from an initial candidate solution.

        Subclasses must implement this method with their optimisation
        algorithm.

        Args:
            x0: Initial candidate solution, normally represented as a
                one-dimensional array of floating-point values.

        Returns:
            An ``OptimisationResult`` describing the candidate solution,
            objective value, iteration count and convergence status.

        Raises:
            NotImplementedError: If the abstract implementation is called
                directly rather than being overridden by a subclass.

        Note:
            This is an abstract interface. The precise validation,
            stopping conditions and optimisation behaviour depend on
            the implementing subclass.
        """
        raise NotImplementedError

    def evaluate(self, x: Array) -> float:
        """Evaluate the optimiser's configured objective function.

        Delegates to ``evaluate_objective``, applying its input and
        objective-result validation.

        Args:
            x: Candidate solution. Must be convertible to a finite,
                real-valued, one-dimensional array.

        Returns:
            The objective function result as a Python ``float``.

        Raises:
            ValueError: If the candidate solution or objective result
                fails validation.
        """
        return evaluate_objective(self.objective, x)
