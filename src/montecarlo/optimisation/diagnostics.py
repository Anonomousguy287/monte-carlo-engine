
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import (
    Array,
    ObjectiveFunction,
    OptimisationResult,
)


GradientFunction = Callable[[Array], Array]


# ---------------------------------------------------------------------
# Shared validation helpers
# ---------------------------------------------------------------------

def _validate_vector(x: Array, name: str = "x") -> Array:
    """Return a validated, finite, one-dimensional float array."""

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
    """Validate a finite, strictly positive real scalar."""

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
    """Evaluate and validate a scalar objective value."""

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
    """Check the minimum interface required from an optimisation result."""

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


# ---------------------------------------------------------------------
# Numerical gradient calculation
# ---------------------------------------------------------------------

def numerical_gradient(
    objective: ObjectiveFunction,
    x: Array,
    step: float = 1e-6,
) -> Array:
    """
    Estimate the gradient using central finite differences.

    The step is scaled by the magnitude of each coordinate.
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


# ---------------------------------------------------------------------
# Gradient checking
# ---------------------------------------------------------------------

def check_gradient(
    objective: ObjectiveFunction,
    analytical_gradient: GradientFunction,
    x: Array,
    step: float = 1e-6,
    tolerance: float = 1e-5,
) -> dict:
    """Compare an analytical gradient against a numerical gradient."""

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


# ---------------------------------------------------------------------
# Convergence analysis
# ---------------------------------------------------------------------

def convergence_rate(history: Sequence[float]) -> dict:
    """
    Estimate convergence behaviour from objective-value history.

    Uses ratios of successive absolute objective changes.
    This is an empirical diagnostic, not a theoretical rate.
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
    """Compare convergence behaviour across optimisation results."""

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


# ---------------------------------------------------------------------
# Constraint violation tracking
# ---------------------------------------------------------------------

def constraint_violation(
    x: Array,
    inequality_constraints: Sequence[Callable[[Array], float]] = (),
    equality_constraints: Sequence[Callable[[Array], float]] = (),
    tolerance: float = 1e-8,
) -> dict:
    """
    Calculate constraint violations.

    Inequality convention: g(x) <= 0
    Equality convention: h(x) = 0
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


# ---------------------------------------------------------------------
# Iteration count comparison
# ---------------------------------------------------------------------

def compare_iterations(
    results: Sequence[OptimisationResult],
) -> list[dict]:
    """Compare iteration counts across optimisation results."""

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


# ---------------------------------------------------------------------
# Function evaluation tracking
# ---------------------------------------------------------------------

class FunctionEvaluationCounter:
    """
    Wrap an objective and count attempted evaluations.

    The counter increments before evaluation, so failed calls
    are counted as attempts too.
    """

    def __init__(self, objective: ObjectiveFunction):
        if not callable(objective):
            raise TypeError("objective must be callable.")

        self.objective = objective
        self.count = 0

    def __call__(self, x: Array) -> float:
        self.count += 1
        return _evaluate_objective(self.objective, x)

    def reset(self) -> None:
        """Reset the evaluation counter."""
        self.count = 0


# ---------------------------------------------------------------------
# Sensitivity to initial conditions
# ---------------------------------------------------------------------

def analyse_initial_conditions(
    optimiser_factory: Callable[[], object],
    initial_points: Sequence[Array],
) -> list[dict]:
    """
    Run a fresh optimiser from each starting point.

    The optimiser must provide a minimise(x0) method.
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


# ---------------------------------------------------------------------
# Sensitivity to hyperparameters
# ---------------------------------------------------------------------

def analyse_hyperparameters(
    optimiser_factory: Callable[[float], object],
    parameter_values: Sequence[float],
    initial_point: Array,
) -> list[dict]:
    """
    Test the effect of one hyperparameter on optimisation.

    A fresh optimiser is created for every parameter value.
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


# ---------------------------------------------------------------------
# Numerical stability
# ---------------------------------------------------------------------

def check_numerical_stability(values: Array) -> dict:
    """
    Inspect values for NaN, infinity and large magnitudes.

    Non-finite values are reported rather than rejected.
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


# ---------------------------------------------------------------------
# Comparison with SciPy
# ---------------------------------------------------------------------

def compare_with_scipy(
    objective: ObjectiveFunction,
    initial_point: Array,
    method: str = "BFGS",
) -> dict:
    """
    Optionally compare minimisation against SciPy.

    SciPy is imported only when this function is called.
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
