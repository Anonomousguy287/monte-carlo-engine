"""Constrained numerical optimisation algorithms and supporting utilities.

Constraint functions are scalar callables of a one-dimensional parameter
array. Inequality constraints use the convention ``g(x) <= 0`` and equality
constraints use ``h(x) = 0``. Algorithms in this module are Python
implementations using numerical derivatives; they do not use the optional
native C++ backend.

The public optimisers return :class:`~montecarlo.optimisation.base.OptimisationResult`
instances. Their convergence flags reflect each implementation's documented
stopping checks and should not be interpreted as a proof of global optimality.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import (
    Array,
    ObjectiveFunction,
    OptimisationConfig,
    OptimisationResult,
    Optimiser,
)


ConstraintFunction = Callable[[Array], float]
ProjectionFunction = Callable[[Array], Array]


# Shared utilities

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
    """Validate lower and upper parameter bounds."""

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


def _validate_constraints(
    constraints: Sequence[ConstraintFunction] | None,
) -> tuple[ConstraintFunction, ...]:
    """Validate a collection of constraint functions."""

    if constraints is None:
        return ()

    if not isinstance(constraints, (list, tuple)):
        raise TypeError("Constraints must be supplied as a list or tuple.")

    if not all(callable(constraint) for constraint in constraints):
        raise TypeError("Every constraint must be callable.")

    return tuple(constraints)


def _constraint_values(
    constraints: Sequence[ConstraintFunction],
    x: Array,
) -> Array:
    """Evaluate a collection of scalar constraint functions."""

    if not constraints:
        return np.empty(0, dtype=float)

    values = np.asarray(
        [constraint(x.copy()) for constraint in constraints],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        raise ValueError("Constraint functions must return finite values.")

    return values


def _numerical_gradient(
    function: Callable[[Array], float],
    x: Array,
    step: float = 1e-6,
) -> Array:
    """Calculate a numerically stable finite-difference gradient."""

    point = _validate_initial_point(x)

    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be positive and finite.")

    def evaluate(candidate: Array) -> float:
        value = np.asarray(function(candidate.copy()))

        if value.ndim != 0 or np.iscomplexobj(value):
            raise ValueError("Objective must return a real scalar.")

        result = float(value)

        return result if np.isfinite(result) else float("inf")

    base_value = evaluate(point)

    if not np.isfinite(base_value):
        raise ValueError("Objective must be finite at the gradient evaluation point.")

    gradient = np.zeros_like(point)

    for i in range(len(point)):
        local_step = step * max(1.0, abs(point[i]))

        forward = point.copy()
        backward = point.copy()

        forward[i] += local_step
        backward[i] -= local_step

        forward_value = evaluate(forward)
        backward_value = evaluate(backward)

        if np.isfinite(forward_value) and np.isfinite(backward_value):
            gradient[i] = (
                forward_value - backward_value
            ) / (2.0 * local_step)

        elif np.isfinite(forward_value):
            gradient[i] = (
                forward_value - base_value
            ) / local_step

        elif np.isfinite(backward_value):
            gradient[i] = (
                base_value - backward_value
            ) / local_step

        else:
            raise ValueError(
                f"Unable to calculate gradient component {i}: "
                "both finite-difference evaluations are non-finite."
            )

    if not np.all(np.isfinite(gradient)):
        raise ValueError("Numerical gradient contains non-finite values.")

    return gradient


def _numerical_hessian(
    function: Callable[[Array], float],
    x: Array,
    step: float = 1e-4,
) -> Array:
    """Calculate a central finite-difference Hessian."""

    point = _validate_initial_point(x)

    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be positive and finite.")

    dimension = len(point)
    hessian = np.zeros((dimension, dimension), dtype=float)

    def evaluate(candidate: Array) -> float:
        value = np.asarray(function(candidate.copy()))

        if value.ndim != 0 or np.iscomplexobj(value):
            raise ValueError("Objective must return a real scalar.")

        result = float(value)

        if not np.isfinite(result):
            raise ValueError(
                "Hessian evaluation encountered a non-finite objective value."
            )

        return result

    for i in range(dimension):
        for j in range(dimension):

            hi = step * max(1.0, abs(point[i]))
            hj = step * max(1.0, abs(point[j]))

            x_pp = point.copy()
            x_pm = point.copy()
            x_mp = point.copy()
            x_mm = point.copy()

            x_pp[i] += hi
            x_pp[j] += hj

            x_pm[i] += hi
            x_pm[j] -= hj

            x_mp[i] -= hi
            x_mp[j] += hj

            x_mm[i] -= hi
            x_mm[j] -= hj

            hessian[i, j] = (
                evaluate(x_pp)
                - evaluate(x_pm)
                - evaluate(x_mp)
                + evaluate(x_mm)
            ) / (4.0 * hi * hj)

    hessian = (hessian + hessian.T) / 2.0

    if not np.all(np.isfinite(hessian)):
        raise ValueError("Numerical Hessian contains non-finite values.")

    return hessian


def _constraint_jacobian(
    constraints: Sequence[ConstraintFunction],
    x: Array,
) -> Array:
    """Calculate the Jacobian of a collection of constraints."""

    if not constraints:
        return np.empty((0, len(x)), dtype=float)

    return np.vstack([
        _numerical_gradient(constraint, x)
        for constraint in constraints
    ])


def _make_result(
    x: Array,
    fun: float,
    iterations: int,
    converged: bool,
    history: list[float],
    message: str,
    metadata: dict | None = None,
) -> OptimisationResult:
    """Create a standard optimisation result."""

    return OptimisationResult(
        x=np.asarray(x, dtype=float).copy(),
        fun=float(fun),
        iterations=iterations,
        converged=converged,
        history=history,
        message=message,
        metadata={} if metadata is None else metadata,
    )


def _project_bounds(
    x: Array,
    lower: Array,
    upper: Array,
) -> Array:
    """Project a point onto box constraints."""

    return np.clip(x, lower, upper)


def _apply_projection(
    projection: ProjectionFunction,
    x: Array,
) -> Array:
    """Apply a custom projection and validate its output."""

    raw = np.asarray(projection(x.copy()))

    if np.iscomplexobj(raw):
        raise ValueError("Projection must return real values.")

    projected = np.asarray(raw, dtype=float)

    if projected.shape != x.shape:
        raise ValueError(
            "Projection must return an array matching the input shape."
        )

    if not np.all(np.isfinite(projected)):
        raise ValueError(
            "Projection must return finite values."
        )

    return projected.copy()


def _constraint_violation(
    inequality_values: Array,
    equality_values: Array,
) -> float:
    """Calculate the total constraint violation."""

    inequality_violation = np.sum(
        np.maximum(inequality_values, 0.0)**2
    )

    equality_violation = np.sum(equality_values**2)

    return float(
        inequality_violation + equality_violation
    )


def _penalised_objective(
    objective: ObjectiveFunction,
    inequality_constraints: Sequence[ConstraintFunction],
    equality_constraints: Sequence[ConstraintFunction],
    penalty: float,
) -> ObjectiveFunction:
    """Create an objective with quadratic constraint penalties."""

    def penalised(x: Array) -> float:

        value = float(objective(x))

        inequalities = _constraint_values(
            inequality_constraints,
            x,
        )

        equalities = _constraint_values(
            equality_constraints,
            x,
        )

        violation = _constraint_violation(
            inequalities,
            equalities,
        )

        return value + 0.5 * penalty * violation

    return penalised



def _gradient_descent(
    objective: ObjectiveFunction,
    x0: Array,
    config: OptimisationConfig,
    bounds: tuple[Array, Array] | None = None,
    projection: ProjectionFunction | None = None,
) -> tuple[Array, float, list[float], bool, int]:
    """Basic gradient descent with backtracking."""

    x = _validate_initial_point(x0)

    if bounds is not None:
        lower, upper = bounds
        x = _project_bounds(x, lower, upper)

    if projection is not None:
        x = _apply_projection(projection, x)

    value = float(objective(x.copy()))

    if not np.isfinite(value):
        raise ValueError(
            "Objective must be finite at the initial point."
        )

    history = [value]

    for iteration in range(config.max_iterations):

        gradient = _numerical_gradient(objective, x)
        gradient_norm = float(np.linalg.norm(gradient))

        if gradient_norm <= config.tolerance:
            return x, value, history, True, iteration

        learning_rate = config.learning_rate
        accepted = False

        for _ in range(25):

            candidate = x - learning_rate * gradient

            if bounds is not None:
                candidate = _project_bounds(
                    candidate,
                    bounds[0],
                    bounds[1],
                )

            if projection is not None:
                candidate = _apply_projection(
                    projection,
                    candidate,
                )

            candidate_value = float(objective(candidate.copy()))

            if (
                np.isfinite(candidate_value)
                and candidate_value <= value
            ):
                accepted = True
                break

            learning_rate *= 0.5

        if not accepted:
            return x, value, history, False, iteration + 1

        improvement = value - candidate_value

        x = candidate
        value = candidate_value
        history.append(value)

        if (
            improvement <= config.tolerance
            and np.linalg.norm(gradient) <= np.sqrt(config.tolerance)
        ):
            return x, value, history, True, iteration + 1

    return x, value, history, False, config.max_iterations


# Penalty Method

class PenaltyMethod(Optimiser):
    """
    Quadratic penalty method.

    Inequality violations and equality errors are added to the
    objective as penalty terms.

    Inequality convention: g(x) <= 0
    Equality convention: h(x) = 0
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        inequality_constraints: Sequence[ConstraintFunction] | None = None,
        equality_constraints: Sequence[ConstraintFunction] | None = None,
        penalty: float = 10.0,
        penalty_growth: float = 10.0,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise a quadratic-penalty constrained optimiser.
        
        Args:
            objective: Callable objective to minimise. It must accept a one-dimensional
                parameter array and return a real scalar.
            inequality_constraints: Optional constraint functions using ``g(x) <= 0``.
                Each function must return one finite real scalar.
            equality_constraints: Optional constraint functions using ``h(x) = 0``.
                Each function must return one finite real scalar.
            penalty: Initial positive penalty coefficient. Defaults to ``10.0``.
            penalty_growth: Multiplicative increase applied to the penalty after an
                outer iteration that has not reached feasibility. Must be greater
                than ``1``. Defaults to ``10.0``.
            config: Shared optimisation configuration. If omitted, the base optimiser
                creates its default configuration.
        
        Raises:
            ValueError: If ``penalty`` is not positive and finite, or
                ``penalty_growth`` is not finite or greater than one.
            TypeError: If either constraint collection is not a list or tuple, or
                contains a non-callable item.
        
        Notes:
            This implementation uses numerical gradients and an inner gradient-
            descent search. The penalty coefficient grows between outer iterations;
            this is a basic educational method rather than a general-purpose
            constrained solver.
        """

        super().__init__(objective, config)

        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("penalty must be positive.")

        if not np.isfinite(penalty_growth) or penalty_growth <= 1:
            raise ValueError("penalty_growth must be greater than 1.")

        self.inequality_constraints = _validate_constraints(
            inequality_constraints
        )

        self.equality_constraints = _validate_constraints(
            equality_constraints
        )

        self.penalty = penalty
        self.penalty_growth = penalty_growth

    def minimise(self, x0: Array) -> OptimisationResult:

        """Minimise the objective subject to the configured constraints.
        
        Args:
            x0: Non-empty, finite one-dimensional initial parameter vector.
        
        Returns:
            OptimisationResult: The best point returned by the penalty iterations.
                ``history`` contains the original objective value after each outer
                iteration. ``metadata`` includes ``constraint_violation`` and
                ``final_penalty``.
        
        Raises:
            ValueError: If ``x0`` is invalid, the objective or a constraint returns
                an invalid/non-finite value during evaluation, or a numerical gradient
                cannot be calculated.
        
        Notes:
            Convergence is based on the squared aggregate constraint violation being
            no greater than ``config.tolerance**2``. The result's ``converged`` flag
            therefore reports the feasibility criterion used here; it is not a
            general proof of global optimality.
        """

        x = _validate_initial_point(x0)
        penalty = self.penalty
        history = []

        converged = False

        for outer_iteration in range(self.config.max_iterations):

            penalised = _penalised_objective(
                self.objective,
                self.inequality_constraints,
                self.equality_constraints,
                penalty,
            )

            x, _, _, inner_converged, _ = _gradient_descent(
                penalised,
                x,
                self.config,
            )

            value = self.evaluate(x)

            inequalities = _constraint_values(
                self.inequality_constraints,
                x,
            )

            equalities = _constraint_values(
                self.equality_constraints,
                x,
            )

            violation = _constraint_violation(
                inequalities,
                equalities,
            )

            history.append(value)

            if violation <= self.config.tolerance**2:
                converged = True
                break

            penalty *= self.penalty_growth

        return _make_result(
            x,
            self.evaluate(x),
            outer_iteration + 1,
            converged,
            history,
            (
                "Constraint tolerance reached."
                if converged
                else "Maximum penalty iterations reached."
            ),
            {
                "constraint_violation": violation,
                "final_penalty": penalty,
            },
        )


# Barrier Method


class BarrierMethod(Optimiser):
    """
    Logarithmic barrier method.

    Requires a strictly feasible starting point for every inequality:
    g(x) < 0.

    Equality constraints are not handled.

    This is a basic barrier implementation using numerical
    gradients and gradient descent.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        inequality_constraints: Sequence[ConstraintFunction],
        barrier_parameter: float = 1.0,
        barrier_reduction: float = 0.2,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise a logarithmic-barrier constrained optimiser.
        
        Args:
            objective: Callable objective to minimise, returning a real scalar.
            inequality_constraints: Non-empty collection of inequality functions
                using the convention ``g(x) <= 0``.
            barrier_parameter: Initial positive logarithmic-barrier coefficient.
                Defaults to ``1.0``.
            barrier_reduction: Factor in the open interval ``(0, 1)`` by which the
                barrier parameter is multiplied after an outer iteration.
                Defaults to ``0.2``.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If the barrier parameter is not positive and finite, the
                reduction factor is outside ``(0, 1)``, or no inequality constraints
                are supplied.
            TypeError: If the constraint collection is not a list or tuple or
                contains a non-callable item.
        
        Notes:
            Equality constraints are not supported. The initial point supplied to
            ``minimise`` must satisfy every inequality strictly.
        """

        super().__init__(objective, config)

        if (
            not np.isfinite(barrier_parameter)
            or barrier_parameter <= 0
        ):
            raise ValueError("barrier_parameter must be positive.")

        if (
            not np.isfinite(barrier_reduction)
            or not 0 < barrier_reduction < 1
        ):
            raise ValueError(
                "barrier_reduction must be between 0 and 1."
            )

        self.inequality_constraints = _validate_constraints(
            inequality_constraints
        )

        if not self.inequality_constraints:
            raise ValueError(
                "At least one inequality constraint is required."
            )

        self.barrier_parameter = float(barrier_parameter)
        self.barrier_reduction = float(barrier_reduction)

    def minimise(self, x0: Array) -> OptimisationResult:

        """Minimise the objective from a strictly feasible initial point.
        
        Args:
            x0: Non-empty, finite one-dimensional point satisfying
                ``g(x0) < 0`` for every inequality constraint.
        
        Returns:
            OptimisationResult: The final point and original objective value.
                ``history`` records objective values after outer iterations.
                ``metadata`` includes the final barrier parameter, estimated duality
                gap, inner convergence status, objective stability, and strict
                feasibility status.
        
        Raises:
            ValueError: If ``x0`` is invalid, any initial constraint value is
                non-finite, the starting point is not strictly feasible, or objective
                and numerical derivative evaluations are invalid.
        
        Notes:
            The method uses numerical gradients and the module's basic gradient-
            descent routine. A result is marked converged only when the inner search,
            strict feasibility, objective-stability check, and estimated duality-gap
            check all pass. This is a simplified educational implementation.
        """

        x = _validate_initial_point(x0)

        values = _constraint_values(
            self.inequality_constraints,
            x,
        )

        if np.any(values >= 0):
            raise ValueError(
                "BarrierMethod requires a strictly feasible starting point."
            )

        barrier = self.barrier_parameter
        constraint_count = len(self.inequality_constraints)

        history = []
        converged = False
        inner_converged = False
        previous_value = None
        objective_stable = False

        outer_iteration = 0

        for outer_iteration in range(self.config.max_iterations):

            def barrier_objective(point: Array) -> float:

                constraint_values = _constraint_values(
                    self.inequality_constraints,
                    point,
                )

                if np.any(constraint_values >= 0):
                    return float("inf")

                return (
                    self.evaluate(point)
                    - barrier * np.sum(np.log(-constraint_values))
                )

            x, _, _, inner_converged, _ = _gradient_descent(
                barrier_objective,
                x,
                self.config,
            )

            final_constraints = _constraint_values(
                self.inequality_constraints,
                x,
            )

            feasible = bool(np.all(final_constraints < 0))

            if not feasible:
                break

            value = self.evaluate(x)
            history.append(value)

            if previous_value is not None:
                objective_change = abs(value - previous_value)

                objective_stable = (
                    objective_change
                    <= np.sqrt(self.config.tolerance)
                    * (1.0 + abs(value))
                )

            previous_value = value

            # For a logarithmic barrier, m * t is an estimate
            # of the duality gap, where m is the number of inequalities.
            duality_gap = constraint_count * barrier

            if (
                inner_converged
                and feasible
                and objective_stable
                and duality_gap <= self.config.tolerance
            ):
                converged = True
                break

            barrier *= self.barrier_reduction

        final_values = _constraint_values(
            self.inequality_constraints,
            x,
        )

        final_feasible = bool(np.all(final_values < 0))

        return _make_result(
            x,
            self.evaluate(x),
            outer_iteration + 1,
            converged and final_feasible,
            history,
            (
                "Barrier method convergence reached."
                if converged and final_feasible
                else "Barrier method stopped without confirmed convergence."
            ),
            {
                "final_barrier_parameter": barrier,
                "duality_gap_estimate": constraint_count * barrier,
                "inner_converged": inner_converged,
                "objective_stable": objective_stable,
                "strictly_feasible": final_feasible,
            },
        )


# Interior Point Method

class InteriorPointMethod(BarrierMethod):
    """
    Basic interior-point method using a decreasing logarithmic barrier.

    This implementation is intended for small educational problems.
    It requires a strictly feasible initial point.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        inequality_constraints: Sequence[ConstraintFunction],
        initial_barrier: float = 1.0,
        reduction: float = 0.2,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise the basic interior-point optimiser.
        
        Args:
            objective: Callable objective to minimise, returning a real scalar.
            inequality_constraints: Non-empty inequality constraints using
                ``g(x) <= 0``.
            initial_barrier: Initial positive logarithmic-barrier parameter.
                Defaults to ``1.0``.
            reduction: Barrier reduction factor strictly between zero and one.
                Defaults to ``0.2``.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If the barrier parameters are invalid or no inequality
                constraints are supplied.
            TypeError: If the constraints are not supplied as a list or tuple of
                callable functions.
        
        Notes:
            This class is a convenience wrapper around :class:`BarrierMethod`; it
            does not implement a separate primal-dual interior-point algorithm.
        """

        super().__init__(
            objective=objective,
            inequality_constraints=inequality_constraints,
            barrier_parameter=initial_barrier,
            barrier_reduction=reduction,
            config=config,
        )


# Augmented Lagrangian Method

class AugmentedLagrangianMethod(Optimiser):
    """
    Augmented Lagrangian method.

    Combines Lagrange multipliers with quadratic constraint penalties.

    Supports equality constraints and inequality constraints.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        equality_constraints: Sequence[ConstraintFunction] | None = None,
        inequality_constraints: Sequence[ConstraintFunction] | None = None,
        penalty: float = 10.0,
        penalty_growth: float = 5.0,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise an augmented-Lagrangian constrained optimiser.
        
        Args:
            objective: Callable objective to minimise, returning a real scalar.
            equality_constraints: Optional equality functions using ``h(x) = 0``.
            inequality_constraints: Optional inequality functions using
                ``g(x) <= 0``.
            penalty: Initial positive quadratic penalty coefficient. Defaults to
                ``10.0``.
            penalty_growth: Multiplicative penalty increase; must be finite and
                greater than one. Defaults to ``5.0``.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If ``penalty`` is not positive and finite, or
                ``penalty_growth`` is not finite and greater than one.
            TypeError: If a constraint collection is not a list or tuple or contains
                a non-callable item.
        
        Notes:
            Equality multipliers are updated without sign restrictions. Inequality
            multipliers are projected onto the non-negative orthant.
        """

        super().__init__(objective, config)

        if penalty <= 0 or not np.isfinite(penalty):
            raise ValueError("penalty must be positive.")

        if penalty_growth <= 1 or not np.isfinite(penalty_growth):
            raise ValueError("penalty_growth must be greater than 1.")

        self.equality_constraints = _validate_constraints(
            equality_constraints
        )

        self.inequality_constraints = _validate_constraints(
            inequality_constraints
        )

        self.penalty = penalty
        self.penalty_growth = penalty_growth

    def minimise(self, x0: Array) -> OptimisationResult:

        """Minimise the objective using augmented-Lagrangian iterations.
        
        Args:
            x0: Non-empty, finite one-dimensional initial parameter vector.
        
        Returns:
            OptimisationResult: The final candidate and original objective value.
                ``history`` records objective values after outer iterations.
                ``metadata`` contains aggregate constraint violation, equality and
                inequality multiplier arrays, and the final penalty coefficient.
        
        Raises:
            ValueError: If ``x0`` is invalid, a constraint returns a non-finite value,
                or objective/gradient evaluation fails validation.
        
        Notes:
            Convergence is determined by the aggregate squared constraint violation
            being no greater than ``config.tolerance**2``. The inner gradient-descent
            convergence flag is not used as the outer stopping criterion.
        """

        x = _validate_initial_point(x0)

        equality_count = len(self.equality_constraints)
        inequality_count = len(self.inequality_constraints)

        equality_multipliers = np.zeros(equality_count)
        inequality_multipliers = np.zeros(inequality_count)

        penalty = self.penalty
        history = []
        converged = False
        violation = float("inf")

        for outer_iteration in range(self.config.max_iterations):

            def augmented_objective(point: Array) -> float:

                equality_values = _constraint_values(
                    self.equality_constraints,
                    point,
                )

                inequality_values = _constraint_values(
                    self.inequality_constraints,
                    point,
                )

                value = self.evaluate(point)

                if equality_count:
                    value += (
                        equality_multipliers @ equality_values
                        + 0.5 * penalty * np.sum(equality_values**2)
                    )

                if inequality_count:
                    shifted = np.maximum(
                        0.0,
                        inequality_multipliers
                        + penalty * inequality_values,
                    )

                    value += (
                        np.sum(shifted**2)
                        - np.sum(inequality_multipliers**2)
                    ) / (2.0 * penalty)

                return float(value)

            x, _, _, _, _ = _gradient_descent(
                augmented_objective,
                x,
                self.config,
            )

            equality_values = _constraint_values(
                self.equality_constraints,
                x,
            )

            inequality_values = _constraint_values(
                self.inequality_constraints,
                x,
            )

            if equality_count:
                equality_multipliers += penalty * equality_values

            if inequality_count:
                inequality_multipliers = np.maximum(
                    0.0,
                    inequality_multipliers
                    + penalty * inequality_values,
                )

            violation = _constraint_violation(
                inequality_values,
                equality_values,
            )

            history.append(self.evaluate(x))

            if violation <= self.config.tolerance**2:
                converged = True
                break

            penalty *= self.penalty_growth

        return _make_result(
            x,
            self.evaluate(x),
            outer_iteration + 1,
            converged,
            history,
            (
                "Constraint tolerance reached."
                if converged
                else "Maximum augmented Lagrangian iterations reached."
            ),
            {
                "constraint_violation": violation,
                "equality_multipliers": equality_multipliers,
                "inequality_multipliers": inequality_multipliers,
                "final_penalty": penalty,
            },
        )


# Projected Gradient Descent

class ProjectedGradientDescent(Optimiser):
    """
    Projected gradient descent.

    Supports box constraints and an optional custom projection function.

    The projection function should accept a point and return its
    projection onto the desired feasible set.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: tuple[Array, Array] | None = None,
        projection: ProjectionFunction | None = None,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise projected gradient descent.
        
        Args:
            objective: Callable objective to minimise, returning a real scalar.
            bounds: Optional ``(lower, upper)`` pair. Each bound may be a scalar,
                broadcast to every parameter, or a one-dimensional array matching
                the parameter dimension. Bounds must be finite and each lower bound
                must be strictly below its corresponding upper bound.
            projection: Optional callable that maps a parameter vector to a point in
                the desired feasible set. Its output must be real, finite, and have
                the same shape as its input.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            TypeError: If ``projection`` is supplied but is not callable.
            ValueError: Bounds are validated when ``minimise`` is called; invalid
                bounds then raise ``ValueError``.
        
        Notes:
            When both bounds and a custom projection are supplied, the bound clipping
            is applied first and the custom projection second, both to the initial
            point and to each candidate step.
        """

        super().__init__(objective, config)

        if projection is not None and not callable(projection):
            raise TypeError("projection must be callable.")

        self.bounds = bounds
        self.projection = projection

    def minimise(self, x0: Array) -> OptimisationResult:

        """Minimise the objective while applying the configured projections.
        
        Args:
            x0: Non-empty, finite one-dimensional initial parameter vector.
        
        Returns:
            OptimisationResult: The final candidate, objective value, iteration
                count, convergence flag, and accepted objective-value history.
        
        Raises:
            ValueError: If ``x0`` or the bounds are invalid, the objective is
                non-finite at the initial point, a numerical gradient cannot be
                calculated, or the custom projection returns an invalid point.
        
        Notes:
            The shared gradient-descent routine uses numerical central differences
            and backtracking. Failure to find an acceptable step stops the search
            without marking it converged.
        """

        x = _validate_initial_point(x0)

        bounds = None

        if self.bounds is not None:
            bounds = _validate_bounds(
                self.bounds,
                len(x),
            )

        result = _gradient_descent(
            self.objective,
            x,
            self.config,
            bounds=bounds,
            projection=self.projection,
        )

        best_x, best_value, history, converged, iterations = result

        return _make_result(
            best_x,
            best_value,
            iterations,
            converged,
            history,
            (
                "Projected gradient convergence reached."
                if converged
                else "Maximum iterations reached."
            ),
        )


# Active Set Method

class ActiveSetMethod(Optimiser):
    """
    Simplified active-set approximation for constrained optimisation.

    Uses a quadratic penalty objective to guide the search towards
    feasibility, then identifies inequality constraints that are
    approximately active at the returned solution.

    This implementation does not solve a sequence of reduced
    equality-constrained subproblems and does not implement the
    full classical active-set algorithm.

    Inequality convention: g(x) <= 0
    Equality convention: h(x) = 0
    """


    def __init__(
        self,
        objective: ObjectiveFunction,
        inequality_constraints: Sequence[ConstraintFunction] | None = None,
        equality_constraints: Sequence[ConstraintFunction] | None = None,
        active_tolerance: float = 1e-4,
        penalty: float = 100.0,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise the simplified active-set approximation.
        
        Args:
            objective: Callable objective to minimise, returning a real scalar.
            inequality_constraints: Optional inequalities using ``g(x) <= 0``.
            equality_constraints: Optional equalities using ``h(x) = 0``.
            active_tolerance: Positive finite threshold used to classify an
                inequality as approximately active when ``abs(g(x))`` is no greater
                than this value. Defaults to ``1e-4``.
            penalty: Positive finite quadratic penalty coefficient. Defaults to
                ``100.0``.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If ``active_tolerance`` or ``penalty`` is not positive and
                finite.
            TypeError: If a constraint collection is not a list or tuple or contains
                a non-callable item.
        
        Notes:
            This is explicitly an approximation: it does not solve classical
            reduced equality-constrained active-set subproblems.
        """

        super().__init__(objective, config)

        if active_tolerance <= 0 or not np.isfinite(active_tolerance):
            raise ValueError("active_tolerance must be positive.")

        if penalty <= 0 or not np.isfinite(penalty):
            raise ValueError("penalty must be positive.")

        self.inequality_constraints = _validate_constraints(
            inequality_constraints
        )

        self.equality_constraints = _validate_constraints(
            equality_constraints
        )

        self.active_tolerance = active_tolerance
        self.penalty = penalty

    def minimise(self, x0: Array) -> OptimisationResult:

        """Run the penalised search and identify approximately active inequalities.
        
        Args:
            x0: Non-empty, finite one-dimensional initial parameter vector.
        
        Returns:
            OptimisationResult: The candidate and original objective value.
                ``metadata`` contains ``active_inequality_indices`` (indices into the
                supplied inequality-constraint sequence) and ``constraint_violation``.
        
        Raises:
            ValueError: If ``x0`` is invalid, a constraint returns a non-finite value,
                or objective/gradient evaluation fails validation.
        
        Notes:
            An inequality is reported as active when its absolute constraint value
            is within ``active_tolerance``. The result is marked converged only when
            the inner search reports convergence and the aggregate constraint
            violation is within the configured tolerance.
        """

        x = _validate_initial_point(x0)

        penalised = _penalised_objective(
            self.objective,
            self.inequality_constraints,
            self.equality_constraints,
            self.penalty,
        )

        x, _, history, converged, iterations = _gradient_descent(
            penalised,
            x,
            self.config,
        )

        inequality_values = _constraint_values(
            self.inequality_constraints,
            x,
        )

        active_indices = np.flatnonzero(
            np.abs(inequality_values) <= self.active_tolerance
        )

        equality_values = _constraint_values(
            self.equality_constraints,
            x,
        )

        violation = _constraint_violation(
            inequality_values,
            equality_values,
        )

        feasible = violation <= self.config.tolerance**2

        return _make_result(
            x,
            self.evaluate(x),
            iterations,
            converged and feasible,
            history,
            (
                "Active-set search completed."
                if converged and feasible
                else "Active-set search stopped without confirmed feasibility."
            ),
            {
                "active_inequality_indices": active_indices,
                "constraint_violation": violation,
            },
        )


# Lagrange Multiplier Method

class LagrangeMultiplierMethod(Optimiser):
    """
    Equality-constrained optimisation using an augmented Lagrangian.

    This class provides a convenient equality-constrained interface
    to AugmentedLagrangianMethod.

    It is not a separate implementation of the classical method of
    Lagrange multipliers.

    Equality constraints use the convention h(x) = 0.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        equality_constraints: Sequence[ConstraintFunction],
        penalty: float = 10.0,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise an equality-constrained augmented-Lagrangian optimiser.
        
        Args:
            objective: Callable objective to minimise, returning a real scalar.
            equality_constraints: Non-empty collection of equality functions using
                ``h(x) = 0``.
            penalty: Positive finite penalty coefficient. Defaults to ``10.0``.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If no equality constraints are supplied or ``penalty`` is
                not positive and finite.
            TypeError: If the equality constraints are not a list or tuple of
                callable functions.
        
        Notes:
            This is a convenience interface to :class:`AugmentedLagrangianMethod`,
            not an independent implementation of the classical multiplier method.
        """

        super().__init__(objective, config)

        self.equality_constraints = _validate_constraints(
            equality_constraints
        )

        if not self.equality_constraints:
            raise ValueError("At least one equality constraint is required.")

        if penalty <= 0 or not np.isfinite(penalty):
            raise ValueError("penalty must be positive.")

        self.penalty = penalty

    def minimise(self, x0: Array) -> OptimisationResult:

        """Minimise the objective subject to the configured equalities.
        
        Args:
            x0: Non-empty, finite one-dimensional initial parameter vector.
        
        Returns:
            OptimisationResult: The result returned by an
                :class:`AugmentedLagrangianMethod` instance.
        
        Raises:
            ValueError: If ``x0`` is invalid or objective/constraint evaluation
                produces invalid values.
        """

        optimiser = AugmentedLagrangianMethod(
            objective=self.objective,
            equality_constraints=self.equality_constraints,
            penalty=self.penalty,
            config=self.config,
        )

        return optimiser.minimise(x0)


# KKT Conditions

class KKTConditions:
    """
    Utilities for evaluating the Karush-Kuhn-Tucker conditions.

    Uses the convention:
        g(x) <= 0
        h(x) = 0

    For minimisation, inequality multipliers must be non-negative.
    """

    @staticmethod
    def evaluate(
        objective: ObjectiveFunction,
        x: Array,
        inequality_constraints: Sequence[ConstraintFunction] | None = None,
        equality_constraints: Sequence[ConstraintFunction] | None = None,
        inequality_multipliers: Array | None = None,
        equality_multipliers: Array | None = None,
        tolerance: float = 1e-5,
    ) -> dict:
        """Calculate residuals for the KKT conditions."""

        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be positive and finite.")

        point = _validate_initial_point(x)

        inequalities = _validate_constraints(
            inequality_constraints
        )

        equalities = _validate_constraints(
            equality_constraints
        )

        g = _constraint_values(inequalities, point)
        h = _constraint_values(equalities, point)

        if inequality_multipliers is None:
            inequality_multipliers = np.zeros(len(g))

        if equality_multipliers is None:
            equality_multipliers = np.zeros(len(h))

        lambda_ineq = np.asarray(
            inequality_multipliers,
            dtype=float,
        )

        lambda_eq = np.asarray(
            equality_multipliers,
            dtype=float,
        )

        if lambda_ineq.shape != g.shape:
            raise ValueError("Inequality multipliers have the wrong shape.")

        if lambda_eq.shape != h.shape:
            raise ValueError("Equality multipliers have the wrong shape.")

        if not np.all(np.isfinite(lambda_ineq)) or not np.all(
            np.isfinite(lambda_eq)
        ):
            raise ValueError("Multipliers must be finite.")

        objective_gradient = _numerical_gradient(
            objective,
            point,
        )

        inequality_jacobian = _constraint_jacobian(
            inequalities,
            point,
        )

        equality_jacobian = _constraint_jacobian(
            equalities,
            point,
        )

        stationarity = objective_gradient.copy()

        if len(g):
            stationarity += inequality_jacobian.T @ lambda_ineq

        if len(h):
            stationarity += equality_jacobian.T @ lambda_eq

        primal_violation = _constraint_violation(g, h)

        dual_violation = float(
            np.sum(np.maximum(-lambda_ineq, 0.0)**2)
        )

        complementarity = (
            float(np.linalg.norm(lambda_ineq * g))
            if len(g)
            else 0.0
        )

        stationarity_residual = float(
            np.linalg.norm(stationarity)
        )

        primal_residual = float(np.sqrt(primal_violation))

        dual_residual = float(np.sqrt(dual_violation))

        satisfied = (
            stationarity_residual <= tolerance
            and primal_residual <= tolerance
            and dual_residual <= tolerance
            and complementarity <= tolerance
        )

        return {
            "satisfied": satisfied,
            "stationarity_residual": stationarity_residual,
            "primal_residual": primal_residual,
            "dual_residual": dual_residual,
            "complementarity_residual": complementarity,
            "inequality_values": g,
            "equality_values": h,
            "inequality_multipliers": lambda_ineq,
            "equality_multipliers": lambda_eq,
        }


# Sequential Quadratic Programming

class SequentialQuadraticProgramming(Optimiser):
    """
    Simplified Sequential Quadratic Programming (SQP).

    Builds a local quadratic model and linearises the constraints.
    A regularised KKT system is solved to obtain search directions,
    with a penalty merit function used for step acceptance.

    The Hessian approximation is updated using BFGS applied to
    changes in the objective gradient. It does not use the full
    Lagrangian-gradient update of a standard SQP implementation.

    Numerical derivatives and a basic line search are used.

    Intended for small, reasonably well-scaled educational problems.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        inequality_constraints: Sequence[ConstraintFunction] | None = None,
        equality_constraints: Sequence[ConstraintFunction] | None = None,
        penalty: float = 10.0,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise the simplified SQP optimiser.
        
        Args:
            objective: Callable objective to minimise, returning a real scalar.
            inequality_constraints: Optional inequalities using ``g(x) <= 0``.
            equality_constraints: Optional equalities using ``h(x) = 0``.
            penalty: Positive finite coefficient used by the merit function.
                Defaults to ``10.0``.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If ``penalty`` is not positive and finite.
            TypeError: If a constraint collection is not a list or tuple or contains
                a non-callable item.
        
        Notes:
            This implementation uses numerical derivatives, a regularised KKT
            system, a basic line search, and a BFGS update based on objective
            gradients. It is a simplified educational SQP variant.
        """

        super().__init__(objective, config)

        if penalty <= 0 or not np.isfinite(penalty):
            raise ValueError("penalty must be positive.")

        self.inequality_constraints = _validate_constraints(
            inequality_constraints
        )

        self.equality_constraints = _validate_constraints(
            equality_constraints
        )

        self.penalty = penalty

    def minimise(self, x0: Array) -> OptimisationResult:

        """Minimise the objective using the simplified SQP iteration.
        
        Args:
            x0: Non-empty, finite one-dimensional initial parameter vector.
        
        Returns:
            OptimisationResult: Final candidate and original objective value.
                ``history`` contains accepted objective values. ``metadata`` contains
                the final constraint violation and approximate Hessian matrix.
        
        Raises:
            ValueError: If ``x0`` is invalid, constraint values or numerical
                derivatives are invalid, or objective evaluations fail validation.
            numpy.linalg.LinAlgError: The KKT solve is retried with least squares;
                a failure of that fallback may propagate.
        
        Notes:
            Convergence requires the internal stopping condition and final
            feasibility check. The Hessian is an approximation, not an exact
            Hessian of the Lagrangian.
        """

        x = _validate_initial_point(x0)
        dimension = len(x)

        hessian = np.eye(dimension)
        penalty = self.penalty

        history = []
        converged = False

        for iteration in range(self.config.max_iterations):

            gradient = _numerical_gradient(
                self.objective,
                x,
            )

            inequality_values = _constraint_values(
                self.inequality_constraints,
                x,
            )

            equality_values = _constraint_values(
                self.equality_constraints,
                x,
            )

            inequality_jacobian = _constraint_jacobian(
                self.inequality_constraints,
                x,
            )

            equality_jacobian = _constraint_jacobian(
                self.equality_constraints,
                x,
            )

            # Include inequality constraints that are active or violated.
            active = np.flatnonzero(
                inequality_values >= -self.config.tolerance
            )

            active_jacobian = inequality_jacobian[active]
            active_values = inequality_values[active]

            constraint_jacobian = np.vstack([
                active_jacobian,
                equality_jacobian,
            ])

            constraint_values = np.concatenate([
                active_values,
                equality_values,
            ])

            constraint_count = len(constraint_values)

            # Regularise the Hessian to improve numerical stability.
            regularised_hessian = (
                hessian + 1e-8 * np.eye(dimension)
            )

            if constraint_count:

                kkt_matrix = np.block([
                    [
                        regularised_hessian,
                        constraint_jacobian.T,
                    ],
                    [
                        constraint_jacobian,
                        np.zeros(
                            (constraint_count, constraint_count)
                        ),
                    ],
                ])

                right_hand_side = -np.concatenate([
                    gradient,
                    constraint_values,
                ])

            else:
                kkt_matrix = regularised_hessian
                right_hand_side = -gradient

            try:
                solution = np.linalg.solve(
                    kkt_matrix,
                    right_hand_side,
                )
            except np.linalg.LinAlgError:
                solution = np.linalg.lstsq(
                    kkt_matrix,
                    right_hand_side,
                    rcond=None,
                )[0]

            direction = solution[:dimension]

            if np.linalg.norm(direction) <= self.config.tolerance:
                converged = True
                break

            current_merit = _penalised_objective(
                self.objective,
                self.inequality_constraints,
                self.equality_constraints,
                penalty,
            )(x)

            step_size = 1.0
            accepted = False

            for _ in range(25):

                candidate = x + step_size * direction

                candidate_merit = _penalised_objective(
                    self.objective,
                    self.inequality_constraints,
                    self.equality_constraints,
                    penalty,
                )(candidate)

                if (
                    np.isfinite(candidate_merit)
                    and candidate_merit < current_merit
                ):
                    accepted = True
                    break

                step_size *= 0.5

            if not accepted:
                penalty *= 10.0

                if penalty > 1e12:
                    break

                continue

            old_x = x.copy()
            old_gradient = gradient.copy()

            x = candidate

            new_gradient = _numerical_gradient(
                self.objective,
                x,
            )

            displacement = x - old_x
            gradient_change = new_gradient - old_gradient

            # BFGS Hessian update.
            curvature = float(
                displacement @ gradient_change
            )

            if curvature > 1e-12:

                hessian_displacement = hessian @ displacement

                quadratic_form = float(
                    displacement @ hessian_displacement
                )

                if quadratic_form > 1e-12:

                    hessian += (
                        np.outer(gradient_change, gradient_change)
                        / curvature
                    )

                    hessian -= (
                        np.outer(
                            hessian_displacement,
                            hessian_displacement,
                        )
                        / quadratic_form
                    )

                    hessian = (
                        hessian + hessian.T
                    ) / 2.0

            history.append(self.evaluate(x))

            values_ineq = _constraint_values(
                self.inequality_constraints,
                x,
            )

            values_eq = _constraint_values(
                self.equality_constraints,
                x,
            )

            violation = _constraint_violation(
                values_ineq,
                values_eq,
            )

            if (
                np.linalg.norm(displacement) <= self.config.tolerance
                and violation <= self.config.tolerance**2
            ):
                converged = True
                break

        final_inequalities = _constraint_values(
            self.inequality_constraints,
            x,
        )

        final_equalities = _constraint_values(
            self.equality_constraints,
            x,
        )

        final_violation = _constraint_violation(
            final_inequalities,
            final_equalities,
        )

        converged = (
            converged
            and final_violation <= self.config.tolerance**2
        )

        return _make_result(
            x,
            self.evaluate(x),
            min(iteration + 1, self.config.max_iterations),
            converged,
            history,
            (
                "SQP convergence reached."
                if converged
                else "SQP stopped without confirmed convergence."
            ),
            {
                "constraint_violation": final_violation,
                "approximate_hessian": hessian,
            },
        )


# Linear Programming

class LinearProgramming(Optimiser):
    """
    Linear programming using a logarithmic barrier approach.

    Minimises:

        c @ x

    Subject to:

        A_ub @ x <= b_ub
        lower <= x <= upper

    A strictly feasible starting point is required.

    This is a basic barrier implementation, not a simplex solver.
    """

    def __init__(
        self,
        objective_coefficients: Array,
        A_ub: Array | None = None,
        b_ub: Array | None = None,
        bounds: tuple[Array, Array] | None = None,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise a linear programme with finite box bounds.
        
        Args:
            objective_coefficients: Non-empty finite one-dimensional coefficient
                vector ``c`` defining the objective ``c @ x``.
            A_ub: Optional two-dimensional inequality matrix in
                ``A_ub @ x <= b_ub``. If omitted, no additional linear inequalities
                are created.
            b_ub: Right-hand-side vector matching the rows of ``A_ub`` when
                ``A_ub`` is supplied.
            bounds: Required ``(lower, upper)`` pair of finite scalar or
                dimension-matched vector bounds. Every lower bound must be strictly
                less than its upper bound.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If coefficients are empty, non-finite, or not one-dimensional;
                if ``A_ub`` is not two-dimensional or has the wrong column count;
                if ``b_ub`` does not match its rows; if linear data are non-finite;
                or if bounds are missing or invalid.
        
        Notes:
            The implementation uses a logarithmic barrier through
            :class:`BarrierMethod`; it is not a simplex algorithm. A strictly
            feasible initial point is required by ``minimise``.
        """

        coefficients = np.asarray(
            objective_coefficients,
            dtype=float,
        )

        if coefficients.ndim != 1 or coefficients.size == 0:
            raise ValueError("Objective coefficients must be a non-empty 1D array.")

        if not np.all(np.isfinite(coefficients)):
            raise ValueError("Objective coefficients must be finite.")

        self.coefficients = coefficients.copy()
        self.dimension = len(coefficients)

        if A_ub is None:
            self.A_ub = np.empty((0, self.dimension))
            self.b_ub = np.empty(0)
        else:
            self.A_ub = np.asarray(A_ub, dtype=float)
            self.b_ub = np.asarray(b_ub, dtype=float)

            if self.A_ub.ndim != 2:
                raise ValueError("A_ub must be a 2D array.")

            if self.A_ub.shape[1] != self.dimension:
                raise ValueError("A_ub has the wrong number of columns.")

            if self.b_ub.shape != (self.A_ub.shape[0],):
                raise ValueError("b_ub must match the rows of A_ub.")

            if not np.all(np.isfinite(self.A_ub)) or not np.all(
                np.isfinite(self.b_ub)
            ):
                raise ValueError("Linear constraints must be finite.")

        if bounds is None:
            raise ValueError(
                "Finite bounds are required by this barrier implementation."
            )

        self.bounds = _validate_bounds(
            bounds,
            self.dimension,
        )

        super().__init__(
            self._linear_objective,
            config,
        )

    def _linear_objective(self, x: Array) -> float:
        return float(self.coefficients @ x)

    def minimise(self, x0: Array) -> OptimisationResult:

        """Solve the configured linear programme from a strictly feasible point.
        
        Args:
            x0: Non-empty, finite one-dimensional initial point with the same
                dimension as ``objective_coefficients``. It must lie strictly
                between all box bounds and strictly satisfy every linear inequality.
        
        Returns:
            OptimisationResult: Result produced by the underlying
                :class:`BarrierMethod`.
        
        Raises:
            ValueError: If ``x0`` has the wrong dimension, is on/outside a box bound,
                or is not strictly feasible for any linear inequality or bound.
                Invalid constraint/objective evaluations may also raise ``ValueError``.
        """

        x = _validate_initial_point(x0)

        if x.shape != (self.dimension,):
            raise ValueError("x0 has the wrong dimension.")

        lower, upper = self.bounds

        if np.any(x <= lower) or np.any(x >= upper):
            raise ValueError(
                "x0 must be strictly inside the parameter bounds."
            )

        constraints = [
            lambda point, row=row, limit=limit: float(
                row @ point - limit
            )
            for row, limit in zip(self.A_ub, self.b_ub)
        ]

        constraints.extend([
            lambda point, i=i: float(lower[i] - point[i])
            for i in range(self.dimension)
        ])

        constraints.extend([
            lambda point, i=i: float(point[i] - upper[i])
            for i in range(self.dimension)
        ])

        constraint_values = _constraint_values(constraints, x)

        if np.any(constraint_values >= 0):
            raise ValueError(
                "x0 must be strictly feasible for all linear constraints "
                "and parameter bounds."
            )

        optimiser = BarrierMethod(
            objective=self.objective,
            inequality_constraints=constraints,
            config=self.config,
        )

        return optimiser.minimise(x)


# Quadratic Programming

class QuadraticProgramming(Optimiser):
    """
    Quadratic programming using a logarithmic barrier approach.

    Minimises:

        0.5 * x.T @ Q @ x + c.T @ x

    Subject to:

        A_ub @ x <= b_ub
        lower <= x <= upper

    A strictly feasible starting point is required.
    """

    def __init__(
        self,
        Q: Array,
        c: Array,
        A_ub: Array | None = None,
        b_ub: Array | None = None,
        bounds: tuple[Array, Array] | None = None,
        config: OptimisationConfig | None = None,
    ) -> None:

        """Initialise a convex quadratic programme with finite box bounds.
        
        Args:
            Q: Finite square symmetric matrix defining the quadratic term.
                It must be positive semidefinite within the implementation's
                numerical tolerance.
            c: Finite one-dimensional vector matching the dimension of ``Q``.
            A_ub: Optional finite two-dimensional matrix for ``A_ub @ x <= b_ub``.
                Its column count must match the dimension of ``Q``.
            b_ub: Optional finite right-hand-side vector with one entry per row of
                ``A_ub`` when ``A_ub`` is supplied.
            bounds: Required ``(lower, upper)`` pair of finite scalar or
                dimension-matched vector bounds, with every lower bound below its
                corresponding upper bound.
            config: Shared optimisation configuration, or ``None`` for defaults.
        
        Raises:
            ValueError: If ``Q`` is not square, ``c`` has the wrong shape, inputs
                contain non-finite values, ``Q`` is not symmetric or positive
                semidefinite, linear constraints have incompatible shapes, or finite
                bounds are missing/invalid.
        
        Notes:
            The objective is ``0.5 * x.T @ Q @ x + c.T @ x``. The implementation
            uses a logarithmic barrier through :class:`BarrierMethod`, not an active
            set or quadratic-programming-specific solver. A strictly feasible
            starting point is required.
        """

        matrix = np.asarray(Q, dtype=float)
        vector = np.asarray(c, dtype=float)

        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Q must be a square matrix.")

        if vector.shape != (matrix.shape[0],):
            raise ValueError("c must match the dimensions of Q.")

        if not np.all(np.isfinite(matrix)) or not np.all(
            np.isfinite(vector)
        ):
            raise ValueError("Q and c must contain finite values.")

        if not np.allclose(matrix, matrix.T, atol=1e-10):
            raise ValueError("Q must be symmetric.")

        if np.min(np.linalg.eigvalsh(matrix)) < -1e-10:
            raise ValueError("Q must be positive semidefinite for convex QP.")

        self.Q = matrix.copy()
        self.c = vector.copy()
        self.dimension = len(vector)

        if A_ub is None:
            self.A_ub = np.empty((0, self.dimension))
            self.b_ub = np.empty(0)
        else:
            self.A_ub = np.asarray(A_ub, dtype=float)
            self.b_ub = np.asarray(b_ub, dtype=float)

            if self.A_ub.ndim != 2:
                raise ValueError("A_ub must be a 2D array.")

            if self.A_ub.shape[1] != self.dimension:
                raise ValueError("A_ub has the wrong number of columns.")

            if self.b_ub.shape != (self.A_ub.shape[0],):
                raise ValueError("b_ub must match the rows of A_ub.")

            if not np.all(np.isfinite(self.A_ub)) or not np.all(
                np.isfinite(self.b_ub)
            ):
                raise ValueError("Linear constraints must be finite.")

        if bounds is None:
            raise ValueError(
                "Finite bounds are required by this barrier implementation."
            )

        self.bounds = _validate_bounds(
            bounds,
            self.dimension,
        )

        super().__init__(
            self._quadratic_objective,
            config,
        )

    def _quadratic_objective(self, x: Array) -> float:

        return float(
            0.5 * x @ self.Q @ x
            + self.c @ x
        )

    def minimise(self, x0: Array) -> OptimisationResult:

        """Solve the configured quadratic programme from a strictly feasible point.
        
        Args:
            x0: Non-empty, finite one-dimensional initial point matching the
                dimension of ``Q``. It must lie strictly inside every box bound and
                satisfy every linear inequality strictly.
        
        Returns:
            OptimisationResult: Result produced by the underlying
                :class:`BarrierMethod`.
        
        Raises:
            ValueError: If ``x0`` has the wrong dimension, is on/outside a box bound,
                or is not strictly feasible for any linear inequality or bound.
                Invalid constraint/objective evaluations may also raise ``ValueError``.
        """

        x = _validate_initial_point(x0)

        if x.shape != (self.dimension,):
            raise ValueError("x0 has the wrong dimension.")

        lower, upper = self.bounds

        if np.any(x <= lower) or np.any(x >= upper):
            raise ValueError(
                "x0 must be strictly inside the parameter bounds."
            )

        constraints = [
            lambda point, row=row, limit=limit: float(
                row @ point - limit
            )
            for row, limit in zip(self.A_ub, self.b_ub)
        ]

        constraints.extend([
            lambda point, i=i: float(lower[i] - point[i])
            for i in range(self.dimension)
        ])

        constraints.extend([
            lambda point, i=i: float(point[i] - upper[i])
            for i in range(self.dimension)
        ])

        constraint_values = _constraint_values(constraints, x)

        if np.any(constraint_values >= 0):
            raise ValueError(
                "x0 must be strictly feasible for all linear constraints "
                "and parameter bounds."
            )

        optimiser = BarrierMethod(
            objective=self.objective,
            inequality_constraints=constraints,
            config=self.config,
        )

        return optimiser.minimise(x)


# Convex Optimisation

class ConvexOptimisation(ProjectedGradientDescent):
    """
    Basic convex optimisation using projected gradient descent.

    Supports box constraints and an optional custom projection.

    The class does not automatically prove that an objective is convex.
    The user is responsible for supplying a convex objective function.
    """

    pass