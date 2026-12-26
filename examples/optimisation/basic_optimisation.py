
"""
Basic optimisation example.

Demonstrates the public optimisation API using a two-dimensional
quadratic objective function.
"""

from __future__ import annotations

import numpy as np

from montecarlo.optimisation import (
    GradientDescent,
    OptimisationConfig,
    numerical_gradient,
    check_gradient,
)


# Objective function

def objective(x: np.ndarray) -> float:
    """
    Evaluate a two-dimensional quadratic objective.

    The function is:

        f(x) = (x[0] - 3)^2 + 2(x[1] + 2)^2

    Its global minimum is:

        x* = [3, -2]
        f(x*) = 0

    The function is smooth, differentiable and strictly convex.
    """
    return float(
        (x[0] - 3.0) ** 2
        + 2.0 * (x[1] + 2.0) ** 2
    )


def analytical_gradient(x: np.ndarray) -> np.ndarray:
    """
    Calculate the analytical gradient of the objective.

    The gradient is:

        ∇f(x) = [2(x[0] - 3), 4(x[1] + 2)]
    """
    return np.array(
        [
            2.0 * (x[0] - 3.0),
            4.0 * (x[1] + 2.0),
        ],
        dtype=float,
    )


# Reporting utilities

def print_section(title: str) -> None:
    """Print a formatted section heading."""
    print(f"\n{'-' * 60}")
    print(title)
    print("-" * 60)


def print_vector(label: str, values: np.ndarray) -> None:
    """Print a numerical vector in a readable format."""
    formatted = np.array2string(
        np.asarray(values),
        precision=8,
        suppress_small=True,
    )
    print(f"{label:<25} {formatted}")


# Main example

def main() -> None:
    """Run the optimisation example."""

    print("=" * 60)
    print("BASIC OPTIMISATION EXAMPLE")
    print("=" * 60)

    # 1. Define the optimisation problem

    print_section("1. Optimisation problem")

    initial_point = np.array(
        [8.0, 5.0],
        dtype=float,
    )

    expected_solution = np.array(
        [3.0, -2.0],
        dtype=float,
    )

    initial_value = objective(initial_point)

    print("Objective function:")
    print("  f(x) = (x[0] - 3)^2 + 2(x[1] + 2)^2")

    print_vector("Initial point:", initial_point)
    print(f"{'Initial objective:':<25} {initial_value:.8f}")

    # 2. Check the gradient implementation

    print_section("2. Gradient verification")

    numerical = numerical_gradient(
        objective,
        initial_point,
    )

    analytical = analytical_gradient(
        initial_point,
    )

    print_vector("Analytical gradient:", analytical)
    print_vector("Numerical gradient:", numerical)

    gradient_check = check_gradient(
        objective,
        analytical_gradient,
        initial_point,
    )

    print(
        f"\nGradient check: "
        f"{'PASS' if gradient_check['passed'] else 'CHECK'}"
    )
    print(
        f"{'Absolute error:':<25} "
        f"{gradient_check['absolute_error']:.3e}"
    )
    print(
        f"{'Relative error:':<25} "
        f"{gradient_check['relative_error']:.3e}"
    )

    # 3. Configure the optimiser

    print_section("3. Optimiser configuration")

    config = OptimisationConfig(
        learning_rate=0.1,
        max_iterations=1_000,
        tolerance=1e-8,
    )

    print(f"Learning rate:          {config.learning_rate}")
    print(f"Maximum iterations:     {config.max_iterations}")
    print(f"Convergence tolerance:  {config.tolerance}")

    # 4. Run gradient descent

    print_section("4. Running gradient descent")

    optimiser = GradientDescent(
        objective=objective,
        config=config,
    )

    result = optimiser.minimise(
        initial_point,
    )

    print("Optimisation completed.")

    # 5. Inspect optimisation results

    print_section("5. Optimisation results")

    print_vector("Optimised solution:", result.x)

    print(f"{'Final objective:':<25} {result.fun:.12f}")
    print(f"{'Iterations:':<25} {result.iterations}")
    print(f"{'Converged:':<25} {result.converged}")
    print(f"{'Message:':<25} {result.message}")

    final_gradient = numerical_gradient(
        objective,
        result.x,
    )

    print_vector("Final gradient:", final_gradient)

    print(
        f"{'Final gradient norm:':<25} "
        f"{np.linalg.norm(final_gradient):.3e}"
    )

    # 6. Compare against the known optimum

    print_section("6. Comparison with the known optimum")

    solution_error = np.linalg.norm(
        result.x - expected_solution,
    )

    objective_error = abs(
        result.fun - objective(expected_solution),
    )

    print_vector("Expected solution:", expected_solution)
    print_vector("Computed solution:", result.x)

    print(f"{'Solution error:':<25} {solution_error:.3e}")
    print(f"{'Objective error:':<25} {objective_error:.3e}")

    solution_check = np.allclose(
        result.x,
        expected_solution,
        rtol=1e-5,
        atol=1e-5,
    )

    objective_check = np.isclose(
        result.fun,
        0.0,
        atol=1e-8,
    )

    print(f"\nSolution accuracy: {'PASS' if solution_check else 'CHECK'}")
    print(f"Objective accuracy: {'PASS' if objective_check else 'CHECK'}")

    # 7. Summary

    print_section("7. Summary")

    print(f"Initial objective value: {initial_value:.8f}")
    print(f"Final objective value:   {result.fun:.12f}")

    all_checks_passed = (
        gradient_check["passed"]
        and result.converged
        and solution_check
        and objective_check
    )

    if all_checks_passed:
        print("\nOptimisation successfully reached the expected minimum.")
    else:
        print("\nOptimisation completed, but one or more checks need reviewing.")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
