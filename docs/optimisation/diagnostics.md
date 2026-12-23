# Optimisation diagnostics

This module provides tools for inspecting and analysing optimisation algorithms and their results.

Diagnostics can help identify numerical issues, assess convergence behaviour and compare the performance of different optimisation methods.

## Available tools

The module includes utilities for:

- **Derivative checking:** checking calculated derivatives against numerical approximations.
- **Constraint inspection:** examining constraint violations for candidate solutions.
- **Convergence comparison:** comparing convergence histories and iteration counts.
- **Objective evaluation counting:** tracking the number of objective function evaluations.
- **Initial-condition analysis:** studying how starting points affect optimisation behaviour.
- **Hyperparameter analysis:** examining the effect of algorithm configuration settings.
- **Numerical stability inspection:** investigating numerical behaviour during optimisation.
- **SciPy comparison:** optionally comparing results with supported SciPy optimisation methods.

## Optional SciPy dependency

SciPy is imported only when `compare_with_scipy` is called. This means the diagnostic module does not require SciPy simply to be imported.

## Interpreting diagnostic results

Diagnostic outputs are intended to help analyse optimisation runs. They can reveal convergence problems, differences between methods and potential numerical issues.

However, diagnostic results do not by themselves establish that a solution is globally optimal. They should be interpreted alongside the original objective function, constraints and stopping criteria.

## API reference

For complete function signatures, parameter descriptions, return information, exceptions and usage examples, see the [Optimisation Diagnostics API Reference](../api/python/optimisation-diagnostics.md).