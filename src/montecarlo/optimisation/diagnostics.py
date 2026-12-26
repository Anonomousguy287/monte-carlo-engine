"""Diagnostic utilities for numerical optimisation.

This module provides finite-difference gradient checks, convergence and
iteration comparisons, constraint-violation measurements, evaluation
counting, sensitivity analyses, numerical-stability inspection and an
optional comparison with SciPy. These utilities analyse optimisation runs;
they do not implement optimisation algorithms themselves.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import (
    Array,
    ObjectiveFunction,
    OptimisationResult,
)


GradientFunction = Callable[[Array], Array]

# Shared validation helpers

def _validate_vector(x: Array, name: str = "x") -> Array:
    """Validate and copy a finite one-dimensional real vector.

    Args:
        x: Input values to convert to floating-point form.
        name: Name used in validation error messages.

    Returns:
        A copy of the validated vector.

    Raises:
        ValueError: If the input is complex, non-numeric, empty, non-finite or
            not one-dimensional.
    """

    raw = np.asarray(x)

    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values.")

    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc

    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if values.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")

    return values.copy()


def _validate_positive_scalar(value: float, name: str) -> float:
    """Convert a value to a finite, strictly positive float.

    Args:
        value: Scalar value to validate. Boolean values are rejected.
        name: Parameter name used in validation error messages.

    Returns:
        The validated value as a float.

    Raises:
        ValueError: If the value is not convertible to a finite positive number.
    """

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive real number.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a positive real number."
        ) from exc

    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be positive and finite.")

    return result


def _evaluate_objective(
    objective: ObjectiveFunction,
    x: Array,
) -> float:
    """Evaluate an objective and validate its scalar result.

    Args:
        objective: Callable receiving a parameter vector.
        x: Parameter vector passed to the objective.

    Returns:
        The objective value as a finite float.

    Raises:
        TypeError: If ``objective`` is not callable.
        ValueError: If the objective result is complex or cannot be converted to
            a numeric scalar.
        FloatingPointError: If the objective returns a non-finite value.

    Notes:
        Exceptions raised by the objective itself are allowed to propagate.
    """

    if not callable(objective):
        raise TypeError("objective must be callable.")

    value = objective(x)

    if np.iscomplexobj(value):
        raise ValueError("Objective must return a real scalar.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Objective must return a numeric scalar."
        ) from exc

    if not np.isfinite(result):
        raise FloatingPointError(
            "Objective returned a non-finite value."
        )

    return result


def _validate_result(result: OptimisationResult) -> None:
    """Check the minimum result interface required by diagnostics.

    Args:
        result: Object expected to expose ``x``, ``fun``, ``iterations`` and
            ``converged`` attributes.

    Raises:
        TypeError: If a required result attribute is missing.
        ValueError: If ``result.x`` is not a valid finite vector.
        FloatingPointError: If ``result.fun`` is non-finite.
    """

    required = ("x", "fun", "iterations", "converged")

    for attribute in required:
        if not hasattr(result, attribute):
            raise TypeError(
                f"Optimisation result is missing '{attribute}'."
            )

    _validate_vector(result.x, "result.x")

    if not np.isfinite(float(result.fun)):
        raise FloatingPointError(
            "Optimisation result has a non-finite objective."
        )

# Numerical gradient calculation

def numerical_gradient(
    objective: ObjectiveFunction,
    x: Array,
    step: float = 1e-6,
) -> Array:
    """Estimate an objective gradient using central finite differences.

    Each coordinate's perturbation is ``step * max(1, abs(x[i]))``.

    Args:
        objective: Scalar objective function to differentiate numerically.
        x: Non-empty finite parameter vector at which to estimate the gradient.
        step: Positive finite base finite-difference step size.

    Returns:
        A floating-point vector containing the estimated partial derivatives.

    Raises:
        ValueError: If ``x`` or ``step`` is invalid, or objective outputs are not
            real numeric scalars.
        FloatingPointError: If an objective value or resulting gradient is
            non-finite.

    Notes:
        The central-difference estimate requires two objective evaluations per
        coordinate. The objective is not required to provide derivatives.
    """

    x = _validate_vector(x)
    step = _validate_positive_scalar(step, "step")

    gradient = np.zeros_like(x, dtype=float)

    for i in range(len(x)):
        h = step * max(1.0, abs(x[i]))

        x_forward = x.copy()
        x_backward = x.copy()

        x_forward[i] += h
        x_backward[i] -= h

        f_forward = _evaluate_objective(objective, x_forward)
        f_backward = _evaluate_objective(objective, x_backward)

        gradient[i] = (f_forward - f_backward) / (2.0 * h)

    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError(
            "Numerical gradient contains non-finite values."
        )

    return gradient

# Gradient checking

def check_gradient(
    objective: ObjectiveFunction,
    analytical_gradient: GradientFunction,
    x: Array,
    step: float = 1e-6,
    tolerance: float = 1e-5,
) -> dict:
    """Compare an analytical gradient with a central-difference estimate.

    Args:
        objective: Scalar objective function used for the numerical estimate.
        analytical_gradient: Callable returning the analytical gradient at a
            parameter vector.
        x: Non-empty finite point at which both gradients are evaluated.
        step: Positive finite finite-difference step passed to
            :func:`numerical_gradient`.
        tolerance: Positive relative-error threshold used for the pass/fail flag.

    Returns:
        A dictionary containing ``analytical_gradient``, ``numerical_gradient``,
        ``absolute_error``, ``relative_error`` and boolean ``passed`` fields.
        Errors are Euclidean norms; relative error is normalised by the larger
        gradient norm, with a floor of ``1e-12``.

    Raises:
        TypeError: If ``analytical_gradient`` is not callable.
        ValueError: If inputs or gradient shapes/values are invalid.
        FloatingPointError: If either gradient contains non-finite values.
    """

    if not callable(analytical_gradient):
        raise TypeError("analytical_gradient must be callable.")

    x = _validate_vector(x)
    tolerance = _validate_positive_scalar(tolerance, "tolerance")

    analytical_raw = np.asarray(analytical_gradient(x.copy()))

    if np.iscomplexobj(analytical_raw):
        raise ValueError("Analytical gradient must be real.")

    try:
        analytical = np.asarray(analytical_raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Analytical gradient must contain numeric values."
        ) from exc

    numerical = numerical_gradient(objective, x, step)

    if analytical.shape != numerical.shape:
        raise ValueError(
            "Analytical and numerical gradients must have "
            "the same shape."
        )

    if not np.all(np.isfinite(analytical)):
        raise FloatingPointError(
            "Analytical gradient contains non-finite values."
        )

    difference = analytical - numerical
    absolute_error = float(np.linalg.norm(difference))

    denominator = max(
        float(np.linalg.norm(analytical)),
        float(np.linalg.norm(numerical)),
        1e-12,
    )

    relative_error = absolute_error / denominator

    return {
        "analytical_gradient": analytical,
        "numerical_gradient": numerical,
        "absolute_error": absolute_error,
        "relative_error": float(relative_error),
        "passed": bool(relative_error <= tolerance),
    }

# Convergence analysis

def convergence_rate(history: Sequence[float]) -> dict:
    """Summarise empirical changes in an objective-value history.

    The reported convergence ratio is the final absolute change divided by the
    previous absolute change, when that previous change is non-zero. This is a
    local empirical diagnostic, not a theoretical convergence rate.

    Args:
        history: One-dimensional sequence of real objective values.

    Returns:
        A dictionary with iteration count, initial and final values, average and
        final absolute changes, and an optional ``convergence_ratio``. Change and
        ratio fields are ``None`` when insufficient history is available.

    Raises:
        ValueError: If history is complex, non-numeric or not one-dimensional.
        FloatingPointError: If history contains non-finite values.
    """

    raw = np.asarray(history)

    if np.iscomplexobj(raw):
        raise ValueError("History must contain real values.")

    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("History must be numeric.") from exc

    if values.ndim != 1:
        raise ValueError("History must be one-dimensional.")

    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            "History contains non-finite values."
        )

    if len(values) < 2:
        return {
            "iterations": max(len(values) - 1, 0),
            "initial_value": float(values[0]) if len(values) else None,
            "final_value": float(values[-1]) if len(values) else None,
            "average_change": None,
            "final_change": None,
            "convergence_ratio": None,
        }

    changes = np.abs(np.diff(values))

    average_change = float(np.mean(changes))
    final_change = float(changes[-1])

    if len(changes) > 1 and changes[-2] > 0:
        ratio = final_change / changes[-2]
    else:
        ratio = None

    return {
        "iterations": len(values) - 1,
        "initial_value": float(values[0]),
        "final_value": float(values[-1]),
        "average_change": average_change,
        "final_change": final_change,
        "convergence_ratio": (
            float(ratio) if ratio is not None else None
        ),
    }


def compare_convergence(
    results: Sequence[OptimisationResult],
) -> list[dict]:
    """Build convergence summaries for multiple optimisation results.

    Args:
        results: Sequence of result-like objects exposing the attributes required
            by :func:`_validate_result` and an objective ``history``.

    Returns:
        A list of dictionaries, one per input result, containing its index,
        convergence flag, iteration count, final objective and history analysis.

    Raises:
        TypeError: If a result is missing required attributes.
        ValueError: If a result vector or history has an invalid shape or value.
        FloatingPointError: If a result objective or history is non-finite.
    """

    comparisons = []

    for index, result in enumerate(results):
        _validate_result(result)
        analysis = convergence_rate(result.history)

        comparisons.append({
            "result_index": index,
            "converged": result.converged,
            "iterations": result.iterations,
            "final_objective": result.fun,
            "convergence_analysis": analysis,
        })

    return comparisons

# Constraint violation tracking

def constraint_violation(
    x: Array,
    inequality_constraints: Sequence[Callable[[Array], float]] = (),
    equality_constraints: Sequence[Callable[[Array], float]] = (),
    tolerance: float = 1e-8,
) -> dict:
    """Measure inequality and equality constraint violations at a point.

    Inequalities use the convention ``g(x) <= 0`` and equalities use
    ``h(x) = 0``. Each constraint must return a real scalar.

    Args:
        x: Non-empty finite parameter vector.
        inequality_constraints: Sequence of callable inequality constraints.
            Defaults to an empty sequence.
        equality_constraints: Sequence of callable equality constraints.
            Defaults to an empty sequence.
        tolerance: Positive finite maximum violation accepted for feasibility.

    Returns:
        A dictionary containing raw constraint values, summed inequality and
        equality violations, the maximum individual violation, and a boolean
        ``feasible`` flag. Inequality violation is ``max(g(x), 0)`` and equality
        violation is ``abs(h(x))``.

    Raises:
        TypeError: If either constraint collection is not a sequence or contains
            a non-callable item.
        ValueError: If ``x`` or ``tolerance`` is invalid, or a constraint returns
            a non-real/non-numeric value.
        FloatingPointError: If a constraint returns a non-finite value.
    """

    x = _validate_vector(x)
    tolerance = _validate_positive_scalar(tolerance, "tolerance")

    if not isinstance(inequality_constraints, Sequence):
        raise TypeError("inequality_constraints must be a sequence.")

    if not isinstance(equality_constraints, Sequence):
        raise TypeError("equality_constraints must be a sequence.")

    if not all(callable(g) for g in inequality_constraints):
        raise TypeError("All inequality constraints must be callable.")

    if not all(callable(h) for h in equality_constraints):
        raise TypeError("All equality constraints must be callable.")

    inequality_values = np.asarray(
        [
            _evaluate_objective(g, x.copy())
            for g in inequality_constraints
        ],
        dtype=float,
    )

    equality_values = np.asarray(
        [
            _evaluate_objective(h, x.copy())
            for h in equality_constraints
        ],
        dtype=float,
    )

    inequality_violations = np.maximum(inequality_values, 0.0)
    equality_violations = np.abs(equality_values)

    maximum_violation = max(
        float(np.max(inequality_violations, initial=0.0)),
        float(np.max(equality_violations, initial=0.0)),
    )

    return {
        "inequality_values": inequality_values,
        "equality_values": equality_values,
        "inequality_violation": float(
            np.sum(inequality_violations)
        ),
        "equality_violation": float(
            np.sum(equality_violations)
        ),
        "maximum_violation": maximum_violation,
        "feasible": bool(maximum_violation <= tolerance),
    }

# Iteration count comparison

def compare_iterations(
    results: Sequence[OptimisationResult],
) -> list[dict]:
    """Compare iteration counts and final outcomes across results.

    Args:
        results: Sequence of result-like objects exposing ``x``, ``fun``,
            ``iterations`` and ``converged`` attributes.

    Returns:
        A list of dictionaries containing each result's index, iteration count,
        convergence flag and final objective value.

    Raises:
        TypeError: If a result is missing a required attribute.
        ValueError: If a result vector is invalid.
        FloatingPointError: If a final objective is non-finite.
    """

    comparisons = []

    for index, result in enumerate(results):
        _validate_result(result)

        comparisons.append({
            "result_index": index,
            "iterations": result.iterations,
            "converged": result.converged,
            "final_objective": result.fun,
        })

    return comparisons

# Function evaluation tracking

class FunctionEvaluationCounter:
    """
    Wrap an objective and count attempted evaluations.

    The counter increments before evaluation, so failed calls
    are counted as attempts too.
    """

    def __init__(self, objective: ObjectiveFunction):
        """Wrap a callable objective and initialise its attempt counter.

        Args:
            objective: Callable objective function to wrap.

        Raises:
            TypeError: If ``objective`` is not callable.
        """
        if not callable(objective):
            raise TypeError("objective must be callable.")

        self.objective = objective
        self.count = 0

    def __call__(self, x: Array) -> float:
        """Evaluate the wrapped objective and count this evaluation attempt.

        Args:
            x: Parameter vector passed to the wrapped objective.

        Returns:
            The wrapped objective's validated finite scalar value as a float.

        Raises:
            ValueError: If the objective returns a complex or non-numeric scalar.
            FloatingPointError: If the objective returns a non-finite value.

        Notes:
            The counter increments before the objective is called, so failed calls
            are included in ``count``. Exceptions raised by the wrapped objective
            propagate unchanged.
        """
        self.count += 1
        return _evaluate_objective(self.objective, x)

    def reset(self) -> None:
        """Reset the number of attempted objective evaluations.

        After this call, ``count`` is zero.
        """
        self.count = 0

# Sensitivity to initial conditions

def analyse_initial_conditions(
    optimiser_factory: Callable[[], object],
    initial_points: Sequence[Array],
) -> list[dict]:
    """Run an optimiser independently from each supplied starting point.

    A fresh optimiser is created by ``optimiser_factory`` for every point. Each
    instance must provide a callable ``minimise(x0)`` method.

    Args:
        optimiser_factory: Zero-argument callable that creates a new optimiser.
        initial_points: Sequence of non-empty finite starting vectors.

    Returns:
        A list of dictionaries containing each initial point, final point, final
        objective value, iteration count and convergence flag.

    Raises:
        TypeError: If the factory is not callable or an optimiser lacks a callable
            ``minimise`` method.
        ValueError: If a starting point or returned result vector is invalid.
        FloatingPointError: If a returned objective value is non-finite.

    Notes:
        The factory should return an independent optimiser instance on each call
        if runs are intended to be independent.
    """

    if not callable(optimiser_factory):
        raise TypeError("optimiser_factory must be callable.")

    results = []

    for index, initial_point in enumerate(initial_points):
        x0 = _validate_vector(initial_point, "initial_point")

        optimiser = optimiser_factory()

        if not callable(getattr(optimiser, "minimise", None)):
            raise TypeError(
                "Optimiser must provide a callable minimise method."
            )

        result = optimiser.minimise(x0.copy())
        _validate_result(result)

        results.append({
            "initial_point": x0.copy(),
            "final_point": np.asarray(result.x, dtype=float).copy(),
            "final_objective": float(result.fun),
            "iterations": result.iterations,
            "converged": result.converged,
        })

    return results

# Sensitivity to hyperparameters

def analyse_hyperparameters(
    optimiser_factory: Callable[[float], object],
    parameter_values: Sequence[float],
    initial_point: Array,
) -> list[dict]:
    """Measure the effect of one positive hyperparameter across separate runs.

    A fresh optimiser is constructed for each value in ``parameter_values``.

    Args:
        optimiser_factory: Callable accepting one float and returning an optimiser
            with a callable ``minimise(x0)`` method.
        parameter_values: Sequence of finite, strictly positive parameter values.
        initial_point: Non-empty finite starting parameter vector reused for each
            run (passed as a copy).

    Returns:
        A list of dictionaries containing the parameter value, final objective,
        iteration count, convergence flag and final point for each run.

    Raises:
        TypeError: If the factory is not callable or an optimiser lacks a callable
            ``minimise`` method.
        ValueError: If a parameter, initial point or returned result vector is
            invalid.
        FloatingPointError: If a returned objective value is non-finite.
    """

    if not callable(optimiser_factory):
        raise TypeError("optimiser_factory must be callable.")

    x0 = _validate_vector(initial_point, "initial_point")
    results = []

    for parameter in parameter_values:
        parameter = _validate_positive_scalar(
            parameter,
            "parameter",
        )

        optimiser = optimiser_factory(parameter)

        if not callable(getattr(optimiser, "minimise", None)):
            raise TypeError(
                "Optimiser must provide a callable minimise method."
            )

        result = optimiser.minimise(x0.copy())
        _validate_result(result)

        results.append({
            "parameter": float(parameter),
            "final_objective": float(result.fun),
            "iterations": result.iterations,
            "converged": result.converged,
            "final_point": np.asarray(result.x, dtype=float).copy(),
        })

    return results

# Numerical stability

def check_numerical_stability(values: Array) -> dict:
    """Inspect an array for non-finite values and large finite magnitudes.

    Args:
        values: Real numeric array or array-like input. Non-finite entries are
            reported rather than treated as an error.

    Returns:
        A dictionary reporting NaN/infinity presence, whether all entries are
        finite, and the minimum, maximum and maximum absolute finite values.
        Numeric summary fields are ``None`` when no finite entries are present.

    Raises:
        ValueError: If values are complex or cannot be converted to real numbers.
    """

    raw = np.asarray(values)

    if np.iscomplexobj(raw):
        raise ValueError("values must contain real numbers.")

    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("values must be numeric.") from exc

    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]

    if finite_values.size == 0:
        minimum = None
        maximum = None
        maximum_absolute = None
    else:
        minimum = float(np.min(finite_values))
        maximum = float(np.max(finite_values))
        maximum_absolute = float(
            np.max(np.abs(finite_values))
        )

    return {
        "contains_nan": bool(np.any(np.isnan(values))),
        "contains_infinity": bool(np.any(np.isinf(values))),
        "all_finite": bool(np.all(finite_mask)),
        "minimum": minimum,
        "maximum": maximum,
        "maximum_absolute_value": maximum_absolute,
    }

# Comparison with SciPy

def compare_with_scipy(
    objective: ObjectiveFunction,
    initial_point: Array,
    method: str = "BFGS",
) -> dict:
    """Run an optional SciPy minimisation for comparison.

    SciPy is imported only when this function is called, so it is not required
    for importing or using the diagnostics module.

    Args:
        objective: Callable scalar objective function.
        initial_point: Non-empty finite starting parameter vector.
        method: Non-empty SciPy ``optimize.minimize`` method name; defaults to
            ``"BFGS"``.

    Returns:
        A dictionary containing the method name, final point, final objective,
        iteration count, function-evaluation count, convergence flag and message.

    Raises:
        TypeError: If the objective is not callable.
        ValueError: If the method name or initial point is invalid.
        ImportError: If SciPy is not installed.
        RuntimeError: If SciPy returns incomplete result data.
        FloatingPointError: If SciPy returns a non-finite objective.
    """

    if not callable(objective):
        raise TypeError("objective must be callable.")

    if not isinstance(method, str) or not method.strip():
        raise ValueError("method must be a non-empty string.")

    initial_point = _validate_vector(
        initial_point,
        "initial_point",
    )

    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError(
            "SciPy is required for this optional comparison. "
            "Install it separately with: pip install scipy"
        ) from exc

    result = minimize(
        objective,
        initial_point.copy(),
        method=method,
    )

    if not hasattr(result, "x") or not hasattr(result, "fun"):
        raise RuntimeError("SciPy returned an incomplete result.")

    final_point = _validate_vector(result.x, "SciPy result.x")

    try:
        final_objective = float(result.fun)
        iterations = int(result.nit)
        function_evaluations = int(result.nfev)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(
            "SciPy returned incomplete optimisation statistics."
        ) from exc

    if not np.isfinite(final_objective):
        raise FloatingPointError(
            "SciPy returned a non-finite objective."
        )

    return {
        "method": method,
        "final_point": final_point,
        "final_objective": final_objective,
        "iterations": iterations,
        "function_evaluations": function_evaluations,
        "converged": bool(result.success),
        "message": str(result.message),
    }
