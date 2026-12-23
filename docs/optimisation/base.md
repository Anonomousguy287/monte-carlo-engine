# Optimisation foundations

This module defines the shared types and abstractions used by the optimisation algorithms.

Its main components include:

- **Objective evaluation:** provides the shared representation of optimisation objectives.
- **OptimisationConfig:** stores configuration settings for optimisation procedures.
- **ConvergenceCriteria:** defines the conditions used to determine whether an optimisation procedure has converged.
- **OptimisationResult:** represents the outcome of an optimisation run, including the candidate solution, objective value, iteration count, convergence status, message, objective history and optional metadata.
- **Optimiser:** provides the base abstraction used by optimisation algorithms.

These shared components help maintain consistent configuration, result handling and interfaces across the optimisation methods.

## API reference

For complete class and method signatures, parameter descriptions, return information and usage examples, see the [Optimisation Base API Reference](../api/python/optimisation-base.md).