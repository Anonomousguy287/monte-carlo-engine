
"""
Gradient-based optimisation algorithms.

Includes gradient descent, stochastic gradient descent,
mini-batch gradient descent, momentum methods and adaptive
gradient optimisation algorithms.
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


# Gradient Calculation

def numerical_gradient(
    objective: ObjectiveFunction,
    x: Array,
    epsilon: float = 1e-8,
) -> Array:
    """
    Calculate the gradient using central finite differences.
    """

    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError("x must be a 1D array.")

    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain finite values.")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite.")

    gradient = np.zeros_like(x)

    for i in range(len(x)):

        x_forward = x.copy()
        x_backward = x.copy()

        x_forward[i] += epsilon
        x_backward[i] -= epsilon

        gradient[i] = (
            objective(x_forward) - objective(x_backward)
        ) / (2 * epsilon)

    if not np.all(np.isfinite(gradient)):
        raise ValueError("Gradient contains non-finite values.")

    return gradient


# Gradient Descent

class GradientDescent(Optimiser):
    """
    Standard batch gradient descent.
    """

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        history = []

        for iteration in range(self.config.max_iterations):

            value = self.evaluate(x)
            history.append(value)

            gradient = numerical_gradient(self.objective, x)

            if np.linalg.norm(gradient) <= self.config.tolerance:
                return OptimisationResult(
                    x=x,
                    fun=value,
                    iterations=iteration,
                    converged=True,
                    message="Gradient tolerance reached.",
                    history=history,
                )

            x -= self.config.learning_rate * gradient

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


# Stochastic Gradient Descent

class StochasticGradientDescent(Optimiser):
    """
    Stochastic gradient descent using individual samples.

    The objective must accept a sample index when sample-based
    evaluation is required. The optional gradient function should
    accept (x, sample_index).
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        sample_count: int,
        gradient_function: Callable[[Array, int], Array],
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count < 1
        ):
            raise ValueError("sample_count must be a positive integer.")

        if not callable(gradient_function):
            raise TypeError("gradient_function must be callable.")

        self.sample_count = sample_count
        self.gradient_function = gradient_function
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        history = []

        for iteration in range(self.config.max_iterations):

            sample_index = int(self.rng.integers(self.sample_count))

            gradient = np.asarray(
                self.gradient_function(x, sample_index),
                dtype=float,
            )

            if gradient.shape != x.shape or not np.all(np.isfinite(gradient)):
                raise ValueError("Gradient must be finite and match x shape.")

            x -= self.config.learning_rate * gradient

            history.append(self.evaluate(x))

            if len(history) > 1:
                if abs(history[-1] - history[-2]) <= self.config.tolerance:
                    return OptimisationResult(
                        x=x,
                        fun=history[-1],
                        iterations=iteration + 1,
                        converged=True,
                        message="Objective change tolerance reached.",
                        history=history,
                    )

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


# Mini-batch Gradient Descent

class MiniBatchGradientDescent(Optimiser):
    """
    Gradient descent using randomly selected mini-batches.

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

        if sample_count < 1:
            raise ValueError("sample_count must be positive.")

        if batch_size < 1 or batch_size > sample_count:
            raise ValueError("batch_size must be between 1 and sample_count.")

        if not callable(gradient_function):
            raise TypeError("gradient_function must be callable.")

        self.sample_count = sample_count
        self.batch_size = batch_size
        self.gradient_function = gradient_function
        self.rng = np.random.default_rng(self.config.seed)

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        history = []

        for iteration in range(self.config.max_iterations):

            indices = self.rng.choice(
                self.sample_count,
                size=self.batch_size,
                replace=False,
            )

            gradient = np.asarray(
                self.gradient_function(x, indices),
                dtype=float,
            )

            if gradient.shape != x.shape or not np.all(np.isfinite(gradient)):
                raise ValueError("Gradient must be finite and match x shape.")

            x -= self.config.learning_rate * gradient

            history.append(self.evaluate(x))

            if len(history) > 1:
                if abs(history[-1] - history[-2]) <= self.config.tolerance:
                    return OptimisationResult(
                        x=x,
                        fun=history[-1],
                        iterations=iteration + 1,
                        converged=True,
                        message="Objective change tolerance reached.",
                        history=history,
                    )

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


# Momentum Methods

class Momentum(GradientDescent):
    """
    Gradient descent with momentum.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        momentum: float = 0.9,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1).")

        self.momentum = momentum

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()
        velocity = np.zeros_like(x)
        history = []

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        for iteration in range(self.config.max_iterations):

            value = self.evaluate(x)
            history.append(value)

            gradient = numerical_gradient(self.objective, x)

            if np.linalg.norm(gradient) <= self.config.tolerance:
                return OptimisationResult(
                    x=x,
                    fun=value,
                    iterations=iteration,
                    converged=True,
                    message="Gradient tolerance reached.",
                    history=history,
                )

            velocity = self.momentum * velocity + gradient
            x -= self.config.learning_rate * velocity

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


class NesterovAcceleratedGradient(Momentum):
    """
    Nesterov accelerated gradient descent.
    """

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()
        velocity = np.zeros_like(x)
        history = []

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        for iteration in range(self.config.max_iterations):

            lookahead = x - self.momentum * velocity

            gradient = numerical_gradient(
                self.objective,
                lookahead,
            )

            velocity = self.momentum * velocity + gradient
            x -= self.config.learning_rate * velocity

            value = self.evaluate(x)
            history.append(value)

            if np.linalg.norm(gradient) <= self.config.tolerance:
                return OptimisationResult(
                    x=x,
                    fun=value,
                    iterations=iteration + 1,
                    converged=True,
                    message="Gradient tolerance reached.",
                    history=history,
                )

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


# Adaptive Gradient Methods

class Adagrad(GradientDescent):
    """
    Adaptive gradient algorithm.
    """

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()
        accumulated = np.zeros_like(x)
        history = []

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        for iteration in range(self.config.max_iterations):

            value = self.evaluate(x)
            history.append(value)

            gradient = numerical_gradient(self.objective, x)

            if np.linalg.norm(gradient) <= self.config.tolerance:
                return OptimisationResult(
                    x=x,
                    fun=value,
                    iterations=iteration,
                    converged=True,
                    message="Gradient tolerance reached.",
                    history=history,
                )

            accumulated += gradient**2

            x -= (
                self.config.learning_rate
                * gradient
                / (np.sqrt(accumulated) + 1e-8)
            )

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


class RMSProp(GradientDescent):
    """
    RMSProp adaptive gradient algorithm.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        decay_rate: float = 0.9,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if not 0 <= decay_rate < 1:
            raise ValueError("decay_rate must be in [0, 1).")

        self.decay_rate = decay_rate

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()
        average_squared = np.zeros_like(x)
        history = []

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        for iteration in range(self.config.max_iterations):

            value = self.evaluate(x)
            history.append(value)

            gradient = numerical_gradient(self.objective, x)

            if np.linalg.norm(gradient) <= self.config.tolerance:
                return OptimisationResult(
                    x=x,
                    fun=value,
                    iterations=iteration,
                    converged=True,
                    message="Gradient tolerance reached.",
                    history=history,
                )

            average_squared = (
                self.decay_rate * average_squared
                + (1 - self.decay_rate) * gradient**2
            )

            x -= (
                self.config.learning_rate
                * gradient
                / (np.sqrt(average_squared) + 1e-8)
            )

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


class Adam(GradientDescent):
    """
    Adaptive Moment Estimation (Adam).
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:

        super().__init__(objective, config)

        if not 0 <= beta1 < 1:
            raise ValueError("beta1 must be in [0, 1).")

        if not 0 <= beta2 < 1:
            raise ValueError("beta2 must be in [0, 1).")

        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite.")

        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()
        first_moment = np.zeros_like(x)
        second_moment = np.zeros_like(x)
        history = []

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        for iteration in range(1, self.config.max_iterations + 1):

            value = self.evaluate(x)
            history.append(value)

            gradient = numerical_gradient(self.objective, x)

            if np.linalg.norm(gradient) <= self.config.tolerance:
                return OptimisationResult(
                    x=x,
                    fun=value,
                    iterations=iteration - 1,
                    converged=True,
                    message="Gradient tolerance reached.",
                    history=history,
                )

            first_moment = (
                self.beta1 * first_moment
                + (1 - self.beta1) * gradient
            )

            second_moment = (
                self.beta2 * second_moment
                + (1 - self.beta2) * gradient**2
            )

            corrected_first = first_moment / (1 - self.beta1**iteration)
            corrected_second = second_moment / (1 - self.beta2**iteration)

            x -= (
                self.config.learning_rate
                * corrected_first
                / (np.sqrt(corrected_second) + self.epsilon)
            )

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )


class AdamW(Adam):
    """
    Adam with decoupled weight decay.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        weight_decay: float = 0.01,
        config: OptimisationConfig | None = None,
        **kwargs,
    ) -> None:

        super().__init__(objective, config=config, **kwargs)

        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be non-negative and finite.")

        self.weight_decay = weight_decay

    def minimise(self, x0: Array) -> OptimisationResult:

        x = np.asarray(x0, dtype=float).copy()
        first_moment = np.zeros_like(x)
        second_moment = np.zeros_like(x)
        history = []

        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a finite 1D array.")

        for iteration in range(1, self.config.max_iterations + 1):

            value = self.evaluate(x)
            history.append(value)

            gradient = numerical_gradient(self.objective, x)

            if np.linalg.norm(gradient) <= self.config.tolerance:
                return OptimisationResult(
                    x=x,
                    fun=value,
                    iterations=iteration - 1,
                    converged=True,
                    message="Gradient tolerance reached.",
                    history=history,
                )

            first_moment = (
                self.beta1 * first_moment
                + (1 - self.beta1) * gradient
            )

            second_moment = (
                self.beta2 * second_moment
                + (1 - self.beta2) * gradient**2
            )

            corrected_first = first_moment / (1 - self.beta1**iteration)
            corrected_second = second_moment / (1 - self.beta2**iteration)

            x -= (
                self.config.learning_rate
                * (
                    corrected_first
                    / (np.sqrt(corrected_second) + self.epsilon)
                    + self.weight_decay * x
                )
            )

        return OptimisationResult(
            x=x,
            fun=self.evaluate(x),
            iterations=self.config.max_iterations,
            converged=False,
            message="Maximum iterations reached.",
            history=history,
        )
