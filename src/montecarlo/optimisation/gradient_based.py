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


# Validation and numerical utilities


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
    if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value):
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
    return evaluate_objective(objective, x)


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
    """Calculate a numerical gradient using central finite differences.
    
    Each coordinate is perturbed in both directions and the corresponding
    objective values are used to estimate the partial derivative. The step for
    coordinate ``i`` is ``epsilon * max(1, abs(x[i]))``.
    
    Args:
        objective: Callable objective function to minimise.
        x: Non-empty, finite, one-dimensional point at which to evaluate the
            gradient.
        epsilon: Positive finite base step size used by the finite-difference
            approximation.
    
    Returns:
        A one-dimensional NumPy array containing the estimated gradient.
    
    Raises:
        TypeError: If ``objective`` is not callable.
        ValueError: If the point or step size is invalid, an objective evaluation
            is invalid, or the resulting gradient is non-finite.
    
    Notes:
        The objective is evaluated twice per coordinate. The accuracy and
        stability of the estimate depend on the step size and the numerical
        behaviour of the objective function."""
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
    """Calculate a symmetric numerical Hessian matrix.
    
    The Hessian is estimated by taking central finite differences of numerical
    gradients. The resulting matrix is explicitly symmetrised before it is
    returned.
    
    Args:
        objective: Callable objective function to minimise.
        x: Non-empty, finite, one-dimensional point at which to evaluate the
            Hessian.
        epsilon: Positive finite step size passed to the outer finite-difference
            calculation. Numerical gradients use their default step size.
    
    Returns:
        A square NumPy array containing the estimated Hessian.
    
    Raises:
        TypeError: If ``objective`` is not callable.
        ValueError: If the point, step size, objective evaluations, or resulting
            Hessian are invalid or non-finite.
    
    Notes:
        This calculation is computationally expensive because it repeatedly
        evaluates numerical gradients. Its cost grows rapidly with the number
        of variables, and finite-difference error can affect the estimate."""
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


# Standard gradient descent


class GradientDescent(Optimiser):
    """Standard batch gradient descent using numerical derivatives.
    
    At each iteration, the objective gradient is estimated with
    :func:`numerical_gradient`, and the point is updated using the configured
    learning rate. The method stops when the gradient norm reaches the configured
    tolerance or the iteration limit is reached.
    
    Args:
        objective: Callable objective function to minimise.
        config: Optional optimisation configuration. When omitted, the base
            optimiser supplies its default configuration.
    
    Notes:
        This class does not accept an analytical-gradient callback. It uses
        numerical differentiation for every gradient calculation. The learning
        rate is fixed and may need adjustment for the objective being minimised."""

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective starting from an initial point.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result, including the final point and objective value.
        
        Raises:
            ValueError: If the initial point or an objective/gradient evaluation is
                invalid or non-finite."""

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


# Stochastic and mini-batch gradient descent


class StochasticGradientDescent(Optimiser):
    """Stochastic gradient descent using one randomly selected sample per update.
    
    The supplied gradient callback is evaluated for a single sample selected
    uniformly from ``range(sample_count)``. Sampling uses a NumPy random
    generator initialised from ``config.seed``.
    
    Args:
        objective: Full objective function evaluated for reporting the objective
            history and final result.
        sample_count: Positive number of available samples.
        gradient_function: Callable accepting ``(x, sample_index)`` and returning
            a gradient with the same shape as ``x``.
        config: Optional optimisation configuration controlling the iteration
            limit, tolerance, learning rate, and random seed.
    
    Raises:
        TypeError: If ``gradient_function`` is not callable.
        ValueError: If ``sample_count`` is not a positive integer.
    
    Notes:
        The callback is responsible for computing a suitable sample gradient.
        The implementation validates that each returned gradient is finite,
        real-valued, and has the same shape as the current point."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        sample_count: int,
        gradient_function: Callable[[Array, int], Array],
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise stochastic gradient descent.
        
        Args:
            objective: Full objective function to minimise and report.
            sample_count: Positive number of samples available for selection.
            gradient_function: Callback with signature ``gradient_function(x, sample_index)``.
                It must return a gradient matching the shape of ``x``.
            config: Optional optimisation configuration.
        
        Raises:
            TypeError: If the gradient callback is not callable.
            ValueError: If ``sample_count`` is not a positive integer."""

        super().__init__(objective, config)

        self.sample_count = _validate_positive_integer(
            sample_count, "sample_count"
        )

        if not callable(gradient_function):
            raise TypeError("gradient_function must be callable.")

        self.gradient_function = gradient_function

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using randomly selected individual samples.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result. The history records the full objective value
            after each stochastic update.
        
        Raises:
            ValueError: If the initial point or a callback gradient is invalid."""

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
    """Mini-batch gradient descent using randomly selected batches.
    
    Each update selects ``batch_size`` distinct sample indices without
    replacement and passes them to the supplied gradient callback. A seeded
    NumPy generator controls the batch selection.
    
    Args:
        objective: Full objective function to minimise and report.
        sample_count: Positive number of available samples.
        batch_size: Positive number of distinct samples selected per update; it
            cannot exceed ``sample_count``.
        gradient_function: Callable accepting ``(x, batch_indices)`` and returning
            a gradient with the same shape as ``x``.
        config: Optional optimisation configuration.
    
    Raises:
        TypeError: If ``gradient_function`` is not callable.
        ValueError: If either count is invalid or ``batch_size`` exceeds
            ``sample_count``.
    
    Notes:
        The callback is responsible for calculating the batch gradient. Returned
        gradients are checked for shape, real values, and finiteness."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        sample_count: int,
        batch_size: int,
        gradient_function: Callable[[Array, NDArray[np.int64]], Array],
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise mini-batch gradient descent.
        
        Args:
            objective: Full objective function to minimise and report.
            sample_count: Positive number of available samples.
            batch_size: Number of distinct samples selected for each update.
            gradient_function: Callback with signature
                ``gradient_function(x, batch_indices)``. It must return a gradient
                matching the shape of ``x``.
            config: Optional optimisation configuration.
        
        Raises:
            TypeError: If the gradient callback is not callable.
            ValueError: If a count is not positive or the batch size exceeds the
                sample count."""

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
        """Minimise the objective using randomly selected mini-batches.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result. The history records the full objective value
            after each mini-batch update.
        
        Raises:
            ValueError: If the initial point or a callback gradient is invalid."""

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


# Momentum methods


class Momentum(GradientDescent):
    """Gradient descent with classical momentum.
    
    The update combines the current numerical gradient with the previous
    velocity, scaled by ``momentum``. This can smooth updates and influence the
    search direction across iterations.
    
    Args:
        objective: Callable objective function to minimise.
        momentum: Momentum coefficient in the interval ``[0, 1)``.
        config: Optional optimisation configuration.
    
    Raises:
        ValueError: If ``momentum`` is not a finite real value in ``[0, 1)``.
    
    Notes:
        Gradients are calculated numerically. The learning rate and momentum
        coefficient jointly affect the update behaviour."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        momentum: float = 0.9,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise gradient descent with classical momentum.
        
        Args:
            objective: Callable objective function to minimise.
            momentum: Momentum coefficient in the interval ``[0, 1)``.
            config: Optional optimisation configuration.
        
        Raises:
            ValueError: If ``momentum`` is not finite or is outside ``[0, 1)``."""

        super().__init__(objective, config)
        self.momentum = _validate_unit_interval(momentum, "momentum")

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using classical momentum updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result.
        
        Raises:
            ValueError: If the initial point or a numerical gradient is invalid."""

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
    """Gradient descent with Nesterov-style lookahead acceleration.
    
    The gradient is evaluated at a lookahead point formed from the current
    position and momentum velocity. The resulting gradient is then used to update
    the velocity and position.
    
    Args:
        objective: Callable objective function to minimise.
        momentum: Momentum coefficient in the interval ``[0, 1)``.
        config: Optional optimisation configuration.
    
    Notes:
        The constructor and momentum validation are inherited from
        :class:`Momentum`. Gradients are evaluated numerically at the lookahead
        point."""

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using Nesterov accelerated updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result.
        
        Raises:
            ValueError: If the initial point or a numerical gradient is invalid."""

        x = _validate_point(x0)
        velocity = np.zeros_like(x)
        history = []

        for iteration in range(self.config.max_iterations):
            history.append(self.evaluate(x))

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

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )


# Adaptive gradient methods


class Adagrad(GradientDescent):
    """Adaptive gradient descent with a cumulative squared-gradient accumulator.
    
    The squared gradient is accumulated coordinate-wise, and each update is
    scaled by the square root of that accumulator plus ``epsilon``.
    
    Args:
        objective: Callable objective function to minimise.
        epsilon: Positive finite stabilising constant added to the denominator.
        config: Optional optimisation configuration.
    
    Raises:
        ValueError: If ``epsilon`` is not a positive finite real number.
    
    Notes:
        Gradients are calculated numerically. Since the accumulator is cumulative,
        effective coordinate-wise step sizes can continue to decrease over time."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        epsilon: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise Adagrad.
        
        Args:
            objective: Callable objective function to minimise.
            epsilon: Positive finite stabilising constant.
            config: Optional optimisation configuration.
        
        Raises:
            ValueError: If ``epsilon`` is not positive and finite."""

        super().__init__(objective, config)
        self.epsilon = _validate_real(
            epsilon, "epsilon", minimum=0.0, minimum_inclusive=False
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using Adagrad updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result."""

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
    """Adaptive gradient descent using an exponential moving average of squared gradients.
    
    The moving average is updated using ``decay_rate`` and is used to scale each
    coordinate's gradient update.
    
    Args:
        objective: Callable objective function to minimise.
        decay_rate: Moving-average coefficient in the interval ``[0, 1)``.
        epsilon: Positive finite stabilising constant added to the denominator.
        config: Optional optimisation configuration.
    
    Raises:
        ValueError: If ``decay_rate`` or ``epsilon`` is outside its permitted
            range.
    
    Notes:
        Gradients are calculated numerically. The decay rate controls how quickly
        the squared-gradient average responds to recent values."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        decay_rate: float = 0.9,
        epsilon: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise RMSProp.
        
        Args:
            objective: Callable objective function to minimise.
            decay_rate: Moving-average coefficient in the interval ``[0, 1)``.
            epsilon: Positive finite stabilising constant.
            config: Optional optimisation configuration.
        
        Raises:
            ValueError: If either numeric parameter is invalid."""

        super().__init__(objective, config)

        self.decay_rate = _validate_unit_interval(decay_rate, "decay_rate")
        self.epsilon = _validate_real(
            epsilon, "epsilon", minimum=0.0, minimum_inclusive=False
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using RMSProp updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result."""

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
    """Adaptive Moment Estimation (Adam) optimiser.
    
    Adam maintains exponential moving averages of the gradient and squared
    gradient, applies bias correction, and uses the corrected moments to scale
    updates.
    
    Args:
        objective: Callable objective function to minimise.
        beta1: First-moment decay coefficient in the interval ``[0, 1)``.
        beta2: Second-moment decay coefficient in the interval ``[0, 1)``.
        epsilon: Positive finite stabilising constant.
        config: Optional optimisation configuration.
    
    Raises:
        ValueError: If either decay coefficient is outside ``[0, 1)`` or
            ``epsilon`` is not positive and finite.
    
    Notes:
        Gradients are calculated numerically. Adam uses a fixed learning rate
        from the optimisation configuration."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise Adam.
        
        Args:
            objective: Callable objective function to minimise.
            beta1: First-moment decay coefficient in the interval ``[0, 1)``.
            beta2: Second-moment decay coefficient in the interval ``[0, 1)``.
            epsilon: Positive finite stabilising constant.
            config: Optional optimisation configuration.
        
        Raises:
            ValueError: If a decay coefficient or ``epsilon`` is invalid."""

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
        """Run the shared Adam update loop, optionally applying decoupled weight decay.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
            weight_decay: Non-negative finite coefficient applied directly to the
                current parameters in each update. The default of zero gives the
                standard Adam update.
        
        Returns:
            The optimisation result.
        
        Raises:
            ValueError: If the initial point, objective evaluation, or numerical
                gradient is invalid."""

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
            x -= self.config.learning_rate * (
                adaptive_update + weight_decay * x
            )

        return _make_result(
            x, self.objective, self.config.max_iterations, False,
            "Maximum iterations reached.", history,
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using standard Adam updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result."""

        return self._minimise_adam(x0)


class AdamW(Adam):
    """Adam with decoupled weight decay.
    
    This class reuses Adam's moment estimates and bias correction, while applying
    the weight-decay term separately from the adaptive gradient component.
    
    Args:
        objective: Callable objective function to minimise.
        weight_decay: Non-negative finite weight-decay coefficient.
        config: Optional optimisation configuration.
        kwargs (dict): Additional Adam parameters, such as ``beta1``, ``beta2``,
            and ``epsilon``. These are passed to the :class:`Adam` constructor.
    
    Raises:
        ValueError: If ``weight_decay`` is negative, non-finite, or boolean, or
            if an Adam parameter is invalid.
    
    Notes:
        Weight decay is applied in the shared Adam update loop. It is decoupled
        from the adaptive moment calculation."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        weight_decay: float = 0.01,
        config: OptimisationConfig | None = None,
        **kwargs,
    ) -> None:
        """Initialise AdamW.
        
        Args:
            objective: Callable objective function to minimise.
            weight_decay: Non-negative finite weight-decay coefficient.
            config: Optional optimisation configuration.
            **kwargs: Additional keyword arguments forwarded to :class:`Adam`.
        
        Raises:
            ValueError: If ``weight_decay`` or a forwarded Adam parameter is invalid."""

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
        """Minimise the objective using AdamW updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result."""

        return self._minimise_adam(x0, self.weight_decay)


# BFGS and L-BFGS


class BFGS(GradientDescent):
    """BFGS quasi-Newton optimisation using an inverse-Hessian approximation.
    
    The method uses numerical gradients and updates an inverse-Hessian estimate
    from successive point and gradient differences. An Armijo backtracking line
    search can be enabled to select a descent step.
    
    Args:
        objective: Callable objective function to minimise.
        line_search: Whether to use Armijo backtracking for step selection.
        config: Optional optimisation configuration.
    
    Raises:
        ValueError: If ``line_search`` is not boolean.
    
    Notes:
        The inverse-Hessian approximation is reset when the proposed direction
        is not a descent direction or the curvature update is unsuitable.
        Memory use grows quadratically with the number of variables."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        line_search: bool = True,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise BFGS.
        
        Args:
            objective: Callable objective function to minimise.
            line_search: Whether to use Armijo backtracking.
            config: Optional optimisation configuration.
        
        Raises:
            ValueError: If ``line_search`` is not a boolean."""

        super().__init__(objective, config)

        if not isinstance(line_search, (bool, np.bool_)):
            raise ValueError("line_search must be boolean.")

        self.line_search = bool(line_search)

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using BFGS updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result.
        
        Notes:
            If line search is enabled and no acceptable descent step is found, the
            method returns a non-converged result with a line-search failure message."""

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
    """Limited-memory BFGS quasi-Newton optimisation.
    
    L-BFGS approximates the inverse-Hessian action using a bounded history of
    recent point and gradient differences rather than storing a full matrix.
    The implementation uses Armijo backtracking to select descent steps.
    
    Args:
        objective: Callable objective function to minimise.
        memory: Positive maximum number of correction pairs retained.
        config: Optional optimisation configuration.
    
    Raises:
        ValueError: If ``memory`` is not a positive integer.
    
    Notes:
        Gradients are calculated numerically. The memory parameter controls the
        number of stored correction pairs and therefore the additional storage
        required by the method."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        memory: int = 10,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise L-BFGS.
        
        Args:
            objective: Callable objective function to minimise.
            memory: Positive maximum number of correction pairs retained.
            config: Optional optimisation configuration.
        
        Raises:
            ValueError: If ``memory`` is not a positive integer."""

        super().__init__(objective, config)
        self.memory = _validate_positive_integer(memory, "memory")

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using limited-memory BFGS updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result, including the number of stored correction pairs
            in metadata when returned by the implementation.
        
        Notes:
            The method uses Armijo backtracking. If no acceptable descent step is
            found, it returns a non-converged result."""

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


# Nonlinear conjugate gradient


class ConjugateGradient(GradientDescent):
    """Nonlinear conjugate gradient using the Polak-Ribiere+ update.
    
    The search direction is formed from the new negative gradient and a
    non-negative conjugacy coefficient. A backtracking line search is used, and
    the direction is reset to steepest descent when it is not a descent direction.
    
    Args:
        objective: Callable objective function to minimise.
        config: Optional optimisation configuration.
    
    Notes:
        Gradients are calculated numerically. This is a nonlinear method, rather
        than the linear conjugate-gradient solver for symmetric positive-definite
        systems."""

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective using nonlinear conjugate-gradient updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result.
        
        Notes:
            If backtracking cannot find an acceptable descent step, the method returns
            a non-converged result with a line-search failure message."""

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


# Newton's method


class NewtonMethod(GradientDescent):
    """Newton optimisation using numerical gradients and a numerical Hessian.
    
    The Hessian is estimated by finite differences. The method attempts to solve
    a regularised Newton system, increasing diagonal damping when necessary, and
    falls back to the negative gradient if a suitable Newton direction cannot be
    obtained. Armijo backtracking selects the step.
    
    Args:
        objective: Callable objective function to minimise.
        hessian_epsilon: Positive finite step size used by the numerical Hessian.
        regularisation: Non-negative finite initial diagonal regularisation.
        config: Optional optimisation configuration.
    
    Raises:
        ValueError: If either numerical parameter is outside its permitted range.
    
    Notes:
        Hessian estimation is expensive and can be sensitive to finite-difference
        error. The regularisation and fallback improve robustness but do not
        guarantee convergence."""

    def __init__(
        self,
        objective: ObjectiveFunction,
        hessian_epsilon: float = 1e-4,
        regularisation: float = 1e-8,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise Newton's method.
        
        Args:
            objective: Callable objective function to minimise.
            hessian_epsilon: Positive finite finite-difference step size for the
                Hessian.
            regularisation: Non-negative finite initial diagonal regularisation.
            config: Optional optimisation configuration.
        
        Raises:
            ValueError: If ``hessian_epsilon`` is not positive and finite or
                ``regularisation`` is negative or non-finite."""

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
        """Minimise the objective using regularised Newton updates.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result.
        
        Notes:
            The implementation uses numerical derivatives, diagonal damping, a
            gradient-descent fallback direction, and Armijo backtracking. Failure to
            find an acceptable step produces a non-converged result."""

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


# Coordinate descent


class CoordinateDescent(GradientDescent):
    """Coordinate descent using numerical one-dimensional gradient updates.
    
    Each iteration visits the coordinates in order. For each coordinate, the
    corresponding component of the numerical gradient defines a direction along
    that coordinate, and backtracking is used to select an update step.
    
    Args:
        objective: Callable objective function to minimise.
        config: Optional optimisation configuration.
    
    Notes:
        A full numerical gradient is evaluated for each coordinate update, so the
        method can require many objective evaluations. The stopping test is based
        on the movement over a complete coordinate sweep."""

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the objective by updating one coordinate at a time.
        
        Args:
            x0: Initial non-empty, finite, one-dimensional point.
        
        Returns:
            The optimisation result. The movement over the final coordinate sweep is
            included in metadata when convergence is detected."""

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
