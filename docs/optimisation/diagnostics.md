# Optimisation diagnostics

This module provides tools for inspecting and analysing optimisation algorithms and their results.

The diagnostic utilities help assess derivative accuracy, constraint satisfaction, convergence behaviour, numerical stability and the effects of algorithm configuration. They can also support comparisons between optimisation methods and help identify potential issues during an optimisation run.

## Available tools

The module includes utilities for several aspects of optimisation analysis:

- **Derivative checking:** compares calculated derivatives with numerical approximations to help identify errors in gradient implementations.
- **Constraint inspection:** evaluates constraint violations for candidate solutions to assess whether constraints are satisfied.
- **Convergence comparison:** compares optimisation histories and iteration counts to examine how different methods progress.
- **Objective evaluation counting:** tracks objective function evaluations to help assess computational effort.
- **Initial-condition analysis:** examines how different starting points affect optimisation results and convergence behaviour.
- **Hyperparameter analysis:** investigates how algorithm configuration settings influence optimisation performance.
- **Numerical stability inspection:** examines numerical behaviour to help identify potential instability during optimisation.
- **SciPy comparison:** optionally compares results against supported SciPy optimisation methods.

## Using diagnostic results

Diagnostic tools provide additional information about the behaviour of optimisation algorithms. They can help identify:

- Incorrect or inconsistent derivative calculations.
- Remaining constraint violations.
- Differences in convergence speed and objective evaluation counts.
- Sensitivity to initial points and configuration settings.
- Potential numerical stability problems.

These results should be interpreted in the context of the original optimisation problem. For example, a lower objective value or faster convergence does not necessarily mean that a method has found a better solution if constraints or other problem requirements have not been satisfied.

## Limitations and practical considerations

Diagnostic tools support the evaluation of optimisation methods, but they do not guarantee that an algorithm has found a correct or optimal solution.

A few limitations should be considered:

- **Numerical approximations:** derivative checks rely on numerical approximations and may be affected by floating-point error and approximation settings.
- **Problem dependence:** diagnostic results depend on the objective function, constraints, initial conditions and configuration being examined.
- **Comparison fairness:** comparisons are most meaningful when methods are evaluated under equivalent conditions, including evaluation budgets and stopping criteria where applicable.
- **Convergence interpretation:** faster convergence or a lower objective value does not establish global optimality or guarantee that all problem requirements have been satisfied.
- **Diagnostic scope:** the available tools examine selected aspects of optimisation behaviour and do not replace independent validation of the final solution.

## SciPy comparison

The diagnostics module includes a utility for comparing optimisation results with supported SciPy methods.

SciPy is a required project dependency and is installed as part of the standard project setup.

**Limitation:** The SciPy comparison utility has not been extensively tested as part of the project's normal optimisation workflow. Its results should therefore be treated as supplementary rather than as a fully validated benchmark of algorithm performance.

## API reference

For complete function signatures, parameter descriptions, return information, exceptions and usage examples, see the [Optimisation Diagnostics API Reference](../api/python/optimisation-diagnostics.md).