
"""Gradient-based optimisation algorithms.

Includes first-order, stochastic, adaptive and quasi-Newton optimisers.

All optimisers minimise a finite scalar-valued objective function.
Gradients and Hessians are calculated numerically unless an algorithm
receives a sample-gradient callback.

The implementation is NumPy-only. SciPy is not required.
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
    evaluate_objective,
)


# ============================================================
# Validation and numerical utilities
# ============================================================


def _validate_point(x: Array, name: str = "x0") -> Array:
    """Return a finite, non-empty, one-dimensional float vector."""
    raw = np.asarray(x)

    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a finite 1D array of real values.")

    try:
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a finite 1D array of numeric values."
        ) from exc

    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be a finite 1D array (non-empty).")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite 1D array.")

    return result.copy()


def _validate_positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be positive and an integer.")

    if value < 1:
        raise ValueError(f"{name} must be positive and an integer.")

    return int(value)


def _validate_real(
    value: float,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real number.") from exc

    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    if minimum is not None:
        invalid = result < minimum if minimum_inclusive else result <= minimum
        if invalid:
            raise ValueError(f"{name} is below its permitted range.")

    if maximum is not None:
        invalid = result > maximum if maximum_inclusive else result >= maximum
        if invalid:
            raise ValueError(f"{name} is above its permitted range.")

    return result


def _validate_unit_interval(value: float, name: str) -> float:
    """Validate a finite parameter in [0, 1)."""
    result = _validate_real(value, name)

    if not 0.0 <= result < 1.0:
        raise ValueError(f"{name} must be in [0, 1).")

    return result


def _evaluate(objective: ObjectiveFunction, x: Array) -> float:
    """Evaluate an objective and enforce a finite real scalar result."""
    value = evaluate_objective(objective, x)
    raw = np.asarray(value)

    if raw.ndim != 0 or np.iscomplexobj(raw):
        raise ValueError("Objective must return a real scalar.")

    try:
        result = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Objective must return a real scalar.") from exc

    if not np.isfinite(result):
        raise ValueError("Objective returned a non-finite value.")

    return result


def _validate_gradient(gradient: Array, shape: tuple[int, ...]) -> Array:
    raw = np.asarray(gradient)

    if np.iscomplexobj(raw):
        raise ValueError("Gradient must contain real values.")

    try:
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Gradient must contain numeric values.") from exc

    if result.shape != shape:
        raise ValueError("Gradient shape must match x shape.")

    if not np.all(np.isfinite(result)):
        raise ValueError("Gradient must contain only finite values.")

    return result


def numerical_gradient(
    objective: ObjectiveFunction,
    x: Array,
    epsilon: float = 1e-5,
) -> Array:
    """Calculate a central finite-difference gradient.

    The step is scaled separately for each coordinate:
        h_i = epsilon * max(1, abs(x_i))
    """
    if not callable(objective):
        raise TypeError("objective must be callable.")

    point = _validate_point(x)
    epsilon = _validate_real(
        epsilon,
        "epsilon",
        minimum=0.0,
        minimum_inclusive=False,
    )

    gradient = np.empty_like(point)

    for i in range(point.size):
        step = epsilon * max(1.0, abs(point[i]))

        forward = point.copy()
        backward = point.copy()

        forward[i] += step
        backward[i] -= step

        f_forward = _evaluate(objective, forward)
        f_backward = _evaluate(objective, backward)

        gradient[i] = (f_forward - f_backward) / (2.0 * step)

    if not np.all(np.isfinite(gradient)):
        raise ValueError("Numerical gradient contains non-finite values.")

    return gradient


def numerical_hessian(
    objective: ObjectiveFunction,
    x: Array,
    epsilon: float = 1e-4,
) -> Array:
    """Calculate a symmetric Hessian using finite differences of gradients."""
    if not callable(objective):
        raise TypeError("objective must be callable.")

    point = _validate_point(x)
    epsilon = _validate_real(
        epsilon,
        "epsilon",
        minimum=0.0,
        minimum_inclusive=False,
    )

    n = point.size
    hessian = np.empty((n, n), dtype=float)

    for i in range(n):
        step = epsilon * max(1.0, abs(point[i]))

        forward = point.copy()
        backward = point.copy()

        forward[i] += step
        backward[i] -= step

        grad_forward = numerical_gradient(objective, forward)
        grad_backward = numerical_gradient(objective, backward)

        hessian[:, i] = (grad_forward - grad_backward) / (2.0 * step)

    hessian = 0.5 * (hessian + hessian.T)

    if not np.all(np.isfinite(hessian)):
        raise ValueError("Numerical Hessian contains non-finite values.")

    return hessian


def _make_result(
    x: Array,
    objective: ObjectiveFunction,
    iterations: int,
    converged: bool,
    message: str,
    history: list[float],
    **metadata,
) -> OptimisationResult:
    return OptimisationResult(
        x=x.copy(),
        fun=_evaluate(objective, x),
        iterations=iterations,
        converged=converged,
        message=message,
        history=history,
        metadata=metadata,
    )


def _backtracking(
    objective: ObjectiveFunction,
    x: Array,
    direction: Array,
    gradient: Array,
    initial_step: float,
    armijo: float = 1e-4,
    contraction: float = 0.5,
    max_trials: int = 30,
) -> float:
    """Armijo backtracking line search."""
    step = initial_step
    current_value = _evaluate(objective, x)
    directional_derivative = float(np.dot(gradient, direction))

    if directional_derivative >= 0:
        return 0.0

    for _ in range(max_trials):
        candidate = x + step * direction

        try:
            candidate_value = _evaluate(objective, candidate)
        except (ValueError, OverflowError, FloatingPointError):
            candidate_value = np.inf

        if candidate_value <= (
            current_value + armijo * step * directional_derivative
        ):
            return step

        step *= contraction

    return 0.0


# ============================================================
# Standard gradient descent
# ============================================================


class GradientDescent(Optimiser):
    """Standard batch gradient descent."""

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        history = []

        for iteration in range(self.config.max_iterations):
            value = self.evaluate(x)
            history.append(value)

            gradient = numerical_gradient(self.objective, x)
            gradient_norm = float(np.linalg.norm(gradient))

            if gradient_norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=gradient_norm,
                )

            x -= self.config.learning_rate * gradient

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
            gradient_norm=float(
                np.linalg.norm(numerical_gradient(self.objective, x))
            ),
        )


# ============================================================
# Stochastic and mini-batch gradient descent
# ============================================================


class StochasticGradientDescent(Optimiser):
    """Stochastic gradient descent using individual sample gradients.

    gradient_function must accept (x, sample_index).
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        sample_count: int,
        gradient_function: Callable[[Array, int], Array],
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.sample_count = _validate_positive_integer(
            sample_count, "sample_count"
        )

        if not callable(gradient_function):
            raise TypeError("gradient_function must be callable.")

        self.gradient_function = gradient_function

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        rng = np.random.default_rng(self.config.seed)
        history = []

        for iteration in range(self.config.max_iterations):
            index = int(rng.integers(self.sample_count))

            gradient = _validate_gradient(
                self.gradient_function(x.copy(), index), x.shape
            )

            x -= self.config.learning_rate * gradient
            history.append(self.evaluate(x))

            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration + 1, True,
                    "Sample gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


class MiniBatchGradientDescent(Optimiser):
    """Gradient descent using randomly selected mini-batches.

    gradient_function must accept (x, batch_indices).
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        sample_count: int,
        batch_size: int,
        gradient_function: Callable[[Array, NDArray[np.int64]], Array],
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.sample_count = _validate_positive_integer(
            sample_count, "sample_count"
        )
        self.batch_size = _validate_positive_integer(
            batch_size, "batch_size"
        )

        if self.batch_size > self.sample_count:
            raise ValueError("batch_size cannot exceed sample_count.")

        if not callable(gradient_function):
            raise TypeError("gradient_function must be callable.")

        self.gradient_function = gradient_function

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        rng = np.random.default_rng(self.config.seed)
        history = []

        for iteration in range(self.config.max_iterations):
            indices = rng.choice(
                self.sample_count,
                size=self.batch_size,
                replace=False,
            )

            gradient = _validate_gradient(
                self.gradient_function(x.copy(), indices), x.shape
            )

            x -= self.config.learning_rate * gradient
            history.append(self.evaluate(x))

            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration + 1, True,
                    "Mini-batch gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


# ============================================================
# Momentum methods
# ============================================================


class Momentum(GradientDescent):
    """Gradient descent with classical momentum."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        momentum: float = 0.9,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.momentum = _validate_unit_interval(momentum, "momentum")

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        velocity = np.zeros_like(x)
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))

            gradient = numerical_gradient(self.objective, x)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            velocity = self.momentum * velocity + gradient
            x -= self.config.learning_rate * velocity

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


class NesterovAcceleratedGradient(Momentum):
    """Nesterov accelerated gradient descent."""

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        velocity = np.zeros_like(x)
        history = []

        for iteration in range(self.config.max_iterations):
            # Velocity stores accumulated gradients, so the learning
            # rate must be included when calculating the lookahead point.
            lookahead = (
                x - self.config.learning_rate * self.momentum * velocity
            )

            gradient = numerical_gradient(self.objective, lookahead)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Lookahead gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            velocity = self.momentum * velocity + gradient
            x -= self.config.learning_rate * velocity
            history.append(self.evaluate(x))

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


# ============================================================
# Adaptive gradient methods
# ============================================================


class Adagrad(GradientDescent):
    """Adaptive gradient algorithm."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        epsilon: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.epsilon = _validate_real(
            epsilon, "epsilon", minimum=0.0, minimum_inclusive=False
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        accumulated = np.zeros_like(x)
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))

            gradient = numerical_gradient(self.objective, x)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            accumulated += gradient**2
            x -= (
                self.config.learning_rate * gradient
                / (np.sqrt(accumulated) + self.epsilon)
            )

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


class RMSProp(GradientDescent):
    """RMSProp adaptive gradient algorithm."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        decay_rate: float = 0.9,
        epsilon: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.decay_rate = _validate_unit_interval(decay_rate, "decay_rate")
        self.epsilon = _validate_real(
            epsilon, "epsilon", minimum=0.0, minimum_inclusive=False
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        average_squared = np.zeros_like(x)
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))

            gradient = numerical_gradient(self.objective, x)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            average_squared = (
                self.decay_rate * average_squared
                + (1.0 - self.decay_rate) * gradient**2
            )

            x -= (
                self.config.learning_rate * gradient
                / (np.sqrt(average_squared) + self.epsilon)
            )

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


class Adam(GradientDescent):
    """Adaptive Moment Estimation (Adam)."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.beta1 = _validate_unit_interval(beta1, "beta1")
        self.beta2 = _validate_unit_interval(beta2, "beta2")
        self.epsilon = _validate_real(
            epsilon, "epsilon", minimum=0.0, minimum_inclusive=False
        )

    def _minimise_adam(
        self,
        x0: Array,
        weight_decay: float = 0.0,
    ) -> OptimisationResult:
        x = _validate_point(x0)
        first = np.zeros_like(x)
        second = np.zeros_like(x)
        history = []

        for iteration in range(1, self.config.max_iterations + 1):
            history.append(self.evaluate(x))

            gradient = numerical_gradient(self.objective, x)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration - 1, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            first = self.beta1 * first + (1.0 - self.beta1) * gradient
            second = (
                self.beta2 * second
                + (1.0 - self.beta2) * gradient**2
            )

            corrected_first = first / (1.0 - self.beta1**iteration)
            corrected_second = second / (1.0 - self.beta2**iteration)

            adaptive_update = (
                corrected_first
                / (np.sqrt(corrected_second) + self.epsilon)
            )

            # Decoupled weight decay, as used by AdamW.
            x -= self.config.learning_rate * adaptive_update
            x -= self.config.learning_rate * weight_decay * x

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        return self._minimise_adam(x0)


class AdamW(Adam):
    """Adam with decoupled weight decay."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        weight_decay: float = 0.01,
        config: OptimisationConfig | None = None,
        **kwargs,
    ) -> None:
        super().__init__(objective, config=config, **kwargs)

        if isinstance(weight_decay, (bool, np.bool_)):
            raise ValueError("weight_decay must be non-negative and finite.")

        try:
            self.weight_decay = float(weight_decay)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "weight_decay must be non-negative and finite."
            ) from exc

        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative and finite.")

    def minimise(self, x0: Array) -> OptimisationResult:
        return self._minimise_adam(x0, self.weight_decay)


# ============================================================
# BFGS and L-BFGS
# ============================================================


class BFGS(GradientDescent):
    """BFGS quasi-Newton optimisation using an inverse-Hessian estimate."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        line_search: bool = True,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        if not isinstance(line_search, (bool, np.bool_)):
            raise ValueError("line_search must be boolean.")

        self.line_search = bool(line_search)

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        n = x.size
        inverse_hessian = np.eye(n)
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))

            gradient = numerical_gradient(self.objective, x)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            direction = -(inverse_hessian @ gradient)

            if float(np.dot(direction, gradient)) >= 0:
                inverse_hessian = np.eye(n)
                direction = -gradient

            if self.line_search:
                step = _backtracking(
                    self.objective, x, direction, gradient,
                    self.config.learning_rate,
                )

                if step == 0.0:
                    return _make_result(
                        x, self.objective, iteration, False,
                        "Line search failed to find a descent step.",
                        history,
                    )
            else:
                step = self.config.learning_rate

            new_x = x + step * direction
            new_gradient = numerical_gradient(self.objective, new_x)

            s = new_x - x
            y = new_gradient - gradient
            ys = float(np.dot(y, s))

            if ys > 1e-12 * np.linalg.norm(y) * np.linalg.norm(s):
                rho = 1.0 / ys
                identity = np.eye(n)
                left = identity - rho * np.outer(s, y)
                right = identity - rho * np.outer(y, s)

                inverse_hessian = (
                    left @ inverse_hessian @ right
                    + rho * np.outer(s, s)
                )
                inverse_hessian = 0.5 * (
                    inverse_hessian + inverse_hessian.T
                )
            else:
                inverse_hessian = np.eye(n)

            x = new_x

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


class LBFGS(GradientDescent):
    """Limited-memory BFGS quasi-Newton optimisation."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        memory: int = 10,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)
        self.memory = _validate_positive_integer(memory, "memory")

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        s_history: list[Array] = []
        y_history: list[Array] = []
        rho_history: list[float] = []
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))

            gradient = numerical_gradient(self.objective, x)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                    memory_used=len(s_history),
                )

            q = gradient.copy()
            alphas = []

            for s, y, rho in reversed(
                list(zip(s_history, y_history, rho_history))
            ):
                alpha = rho * float(np.dot(s, q))
                alphas.append(alpha)
                q -= alpha * y

            if s_history:
                last_s = s_history[-1]
                last_y = y_history[-1]
                yy = float(np.dot(last_y, last_y))
                gamma = (
                    float(np.dot(last_s, last_y)) / yy
                    if yy > 0 else 1.0
                )
            else:
                gamma = 1.0

            direction = gamma * q

            for (s, y, rho), alpha in zip(
                zip(s_history, y_history, rho_history),
                reversed(alphas),
            ):
                beta = rho * float(np.dot(y, direction))
                direction += s * (alpha - beta)

            direction = -direction

            if float(np.dot(direction, gradient)) >= 0:
                direction = -gradient

            step = _backtracking(
                self.objective,
                x,
                direction,
                gradient,
                self.config.learning_rate,
            )

            if step == 0.0:
                return _make_result(
                    x, self.objective, iteration, False,
                    "Line search failed to find a descent step.",
                    history,
                )

            new_x = x + step * direction
            new_gradient = numerical_gradient(self.objective, new_x)

            s = new_x - x
            y = new_gradient - gradient
            ys = float(np.dot(y, s))

            if ys > 1e-12 * np.linalg.norm(y) * np.linalg.norm(s):
                s_history.append(s.copy())
                y_history.append(y.copy())
                rho_history.append(1.0 / ys)

                if len(s_history) > self.memory:
                    s_history.pop(0)
                    y_history.pop(0)
                    rho_history.pop(0)

            x = new_x

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
            memory_used=len(s_history),
        )


# Common spelling alias.
LBFGSOptimiser = LBFGS


# ============================================================
# Nonlinear conjugate gradient
# ============================================================


class ConjugateGradient(GradientDescent):
    """Nonlinear conjugate gradient using Polak-Ribiere+."""

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        gradient = numerical_gradient(self.objective, x)
        direction = -gradient
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            if float(np.dot(direction, gradient)) >= 0:
                direction = -gradient

            step = _backtracking(
                self.objective, x, direction, gradient,
                self.config.learning_rate,
            )

            if step == 0.0:
                return _make_result(
                    x, self.objective, iteration, False,
                    "Line search failed to find a descent step.",
                    history,
                )

            new_x = x + step * direction
            new_gradient = numerical_gradient(self.objective, new_x)

            denominator = float(np.dot(gradient, gradient))

            if denominator <= np.finfo(float).tiny:
                beta = 0.0
            else:
                beta = max(
                    0.0,
                    float(
                        np.dot(new_gradient, new_gradient - gradient)
                        / denominator
                    ),
                )

            direction = -new_gradient + beta * direction
            x = new_x
            gradient = new_gradient

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


# ============================================================
# Newton's method
# ============================================================


class NewtonMethod(GradientDescent):
    """Newton's method with a numerical Hessian.

    A small diagonal regularisation is applied when the Hessian
    is not positive definite or cannot be solved reliably.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        hessian_epsilon: float = 1e-4,
        regularisation: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        super().__init__(objective, config)

        self.hessian_epsilon = _validate_real(
            hessian_epsilon,
            "hessian_epsilon",
            minimum=0.0,
            minimum_inclusive=False,
        )
        self.regularisation = _validate_real(
            regularisation, "regularisation", minimum=0.0
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))

            gradient = numerical_gradient(self.objective, x)
            norm = float(np.linalg.norm(gradient))

            if norm <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration, True,
                    "Gradient tolerance reached.", history,
                    gradient_norm=norm,
                )

            hessian = numerical_hessian(
                self.objective, x, self.hessian_epsilon
            )

            identity = np.eye(x.size)
            direction = None
            damping = self.regularisation

            for _ in range(12):
                try:
                    candidate = np.linalg.solve(
                        hessian + damping * identity, -gradient
                    )

                    if (
                        np.all(np.isfinite(candidate))
                        and np.dot(candidate, gradient) < 0
                    ):
                        direction = candidate
                        break
                except np.linalg.LinAlgError:
                    pass

                damping = max(1e-8, damping * 10.0)

            if direction is None:
                direction = -gradient

            step = _backtracking(
                self.objective, x, direction, gradient,
                self.config.learning_rate,
            )

            if step == 0.0:
                return _make_result(
                    x, self.objective, iteration, False,
                    "Line search failed to find a descent step.",
                    history,
                )

            x += step * direction

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


# ============================================================
# Coordinate descent
# ============================================================


class CoordinateDescent(GradientDescent):
    """Coordinate descent using one-dimensional gradient updates."""

    def minimise(self, x0: Array) -> OptimisationResult:
        x = _validate_point(x0)
        history = []

        for iteration in range(self.config.max_iterations):
            previous = x.copy()
            history.append(self.evaluate(x))

            for i in range(x.size):
                gradient = numerical_gradient(self.objective, x)
                component = float(gradient[i])

                if abs(component) <= self.config.tolerance:
                    continue

                direction = np.zeros_like(x)
                direction[i] = -component

                step = _backtracking(
                    self.objective,
                    x,
                    direction,
                    gradient,
                    self.config.learning_rate,
                )

                if step > 0:
                    x += step * direction

            movement = float(np.linalg.norm(x - previous))

            if movement <= self.config.tolerance:
                return _make_result(
                    x, self.objective, iteration + 1, True,
                    "Coordinate update tolerance reached.", history,
                    movement=movement,
                )

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )

