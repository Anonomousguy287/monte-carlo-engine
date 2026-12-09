
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import (
    Array,
    ObjectiveFunction,
    OptimisationResult,
)


# Types

GradientFunction = Callable[[Array], Array]


# Numerical gradient calculation

def numerical_gradient(
    objective: ObjectiveFunction,
    x: Array,
    step: float = 1e-6,
) -> Array:
    """
    Estimate the gradient of an objective function using
    central finite differences.
    """

    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array.")

    if step <= 0:
        raise ValueError("step must be positive.")

    gradient = np.zeros_like(x, dtype=float)

    for i in range(len(x)):
        x_forward = x.copy()
        x_backward = x.copy()

        x_forward[i] += step
        x_backward[i] -= step

        f_forward = float(objective(x_forward))
        f_backward = float(objective(x_backward))

        gradient[i] = (
            f_forward - f_backward
        ) / (2.0 * step)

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
    """
    Compare an analytical gradient against a numerical gradient.

    Returns the gradients, their difference and whether the
    comparison passes the specified tolerance.
    """

    x = np.asarray(x, dtype=float)

    analytical = np.asarray(
        analytical_gradient(x),
        dtype=float,
    )

    numerical = numerical_gradient(
        objective,
        x,
        step,
    )

    if analytical.shape != numerical.shape:
        raise ValueError(
            "Analytical and numerical gradients must have "
            "the same shape."
        )

    difference = analytical - numerical

    absolute_error = np.linalg.norm(difference)

    denominator = max(
        np.linalg.norm(analytical),
        np.linalg.norm(numerical),
        1e-12,
    )

    relative_error = absolute_error / denominator

    return {
        "analytical_gradient": analytical,
        "numerical_gradient": numerical,
        "absolute_error": float(absolute_error),
        "relative_error": float(relative_error),
        "passed": bool(relative_error <= tolerance),
    }


# Convergence analysis

def convergence_rate(
    history: Sequence[float],
) -> dict:
    """
    Estimate convergence behaviour from an objective-value history.

    The rate is based on successive absolute changes in objective
    values. It is a diagnostic estimate, not a proof of a
    theoretical convergence rate.
    """

    values = np.asarray(history, dtype=float)

    if values.ndim != 1:
        raise ValueError("History must be one-dimensional.")

    if len(values) < 2:
        return {
            "iterations": max(len(values) - 1, 0),
            "initial_value": float(values[0]) if len(values) else None,
            "final_value": float(values[-1]) if len(values) else None,
            "average_change": None,
            "final_change": None,
            "convergence_ratio": None,
        }

    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            "History contains non-finite values."
        )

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
        "convergence_ratio": ratio,
    }


def compare_convergence(
    results: Sequence[OptimisationResult],
) -> list[dict]:
    """
    Compare convergence behaviour across optimisation results.
    """

    comparisons = []

    for index, result in enumerate(results):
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
) -> dict:
    """
    Calculate constraint violations.

    Inequality convention:
        g(x) <= 0

    Equality convention:
        h(x) = 0
    """

    x = np.asarray(x, dtype=float)

    inequality_values = np.asarray(
        [float(g(x)) for g in inequality_constraints],
        dtype=float,
    )

    equality_values = np.asarray(
        [float(h(x)) for h in equality_constraints],
        dtype=float,
    )

    if not (
        np.all(np.isfinite(inequality_values))
        and np.all(np.isfinite(equality_values))
    ):
        raise FloatingPointError(
            "Constraint functions returned non-finite values."
        )

    inequality_violations = np.maximum(
        inequality_values,
        0.0,
    )

    equality_violations = np.abs(equality_values)

    return {
        "inequality_values": inequality_values,
        "equality_values": equality_values,
        "inequality_violation": float(
            np.sum(inequality_violations)
        ),
        "equality_violation": float(
            np.sum(equality_violations)
        ),
        "maximum_violation": float(
            max(
                np.max(inequality_violations, initial=0.0),
                np.max(equality_violations, initial=0.0),
            )
        ),
        "feasible": bool(
            np.all(inequality_violations <= 1e-8)
            and np.all(equality_violations <= 1e-8)
        ),
    }


# Iteration count comparison

def compare_iterations(
    results: Sequence[OptimisationResult],
) -> list[dict]:
    """
    Compare the number of iterations used by different optimisers.
    """

    return [
        {
            "result_index": index,
            "iterations": result.iterations,
            "converged": result.converged,
            "final_objective": result.fun,
        }
        for index, result in enumerate(results)
    ]


# Function evaluation tracking

class FunctionEvaluationCounter:
    """
    Wrap an objective function and count how many times it is called.
    """

    def __init__(self, objective: ObjectiveFunction):
        self.objective = objective
        self.count = 0

    def __call__(self, x: Array) -> float:
        self.count += 1
        return float(self.objective(x))

    def reset(self) -> None:
        self.count = 0


# Sensitivity to initial conditions

def analyse_initial_conditions(
    optimiser_factory: Callable[[], object],
    initial_points: Sequence[Array],
) -> list[dict]:
    """
    Run an optimiser from several starting points.

    optimiser_factory should return a fresh optimiser each time.
    Each optimiser must provide a minimise(x0) method.
    """

    results = []

    for index, initial_point in enumerate(initial_points):
        optimiser = optimiser_factory()

        result = optimiser.minimise(
            np.asarray(initial_point, dtype=float)
        )

        results.append({
            "initial_point": np.asarray(
                initial_point,
                dtype=float,
            ).copy(),
            "final_point": result.x.copy(),
            "final_objective": result.fun,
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
    """
    Test how changing one hyperparameter affects optimisation.

    optimiser_factory receives one parameter value and should
    return a new optimiser configured with that value.
    """

    results = []

    for parameter in parameter_values:
        optimiser = optimiser_factory(parameter)

        result = optimiser.minimise(
            np.asarray(initial_point, dtype=float)
        )

        results.append({
            "parameter": float(parameter),
            "final_objective": result.fun,
            "iterations": result.iterations,
            "converged": result.converged,
            "final_point": result.x.copy(),
        })

    return results


# Numerical stability

def check_numerical_stability(
    values: Array,
) -> dict:
    """
    Inspect numerical values for NaN, infinity and unusually
    large magnitudes.
    """

    values = np.asarray(values, dtype=float)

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
    """
    Optionally compare an objective minimisation with SciPy.

    SciPy is imported only when this function is called.
    It is not a required project dependency.
    """

    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError(
            "SciPy is required for this optional comparison. "
            "Install it separately with: pip install scipy"
        ) from exc

    initial_point = np.asarray(
        initial_point,
        dtype=float,
    )

    result = minimize(
        objective,
        initial_point,
        method=method,
    )

    return {
        "method": method,
        "final_point": np.asarray(result.x, dtype=float),
        "final_objective": float(result.fun),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "converged": bool(result.success),
        "message": str(result.message),
    }
