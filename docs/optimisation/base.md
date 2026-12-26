# Optimisation foundations

This module provides the shared types, interfaces and utility functions used by the optimisation algorithms in this package.

These components establish a consistent structure for configuring optimisation procedures, evaluating objective functions, checking convergence and representing optimisation results.

## Core components

The module provides the following components:

- **Objective evaluation:** provides a shared mechanism for evaluating objective functions and validating their outputs.
- **OptimisationConfig:** stores common optimisation settings, including the maximum number of iterations, convergence tolerance, learning rate and optional random seed.
- **ConvergenceCriteria:** tracks optimisation progress and determines whether the configured convergence conditions have been satisfied.
- **OptimisationResult:** represents the outcome of an optimisation run, including the candidate solution, objective value, iteration count, convergence status, message, objective history and optional metadata.
- **Optimiser:** defines the base interface used by concrete optimisation algorithms.

These components help maintain consistent configuration, convergence tracking and result handling across the optimisation package.

## Limitations and practical considerations

The foundations module provides common infrastructure rather than implementing optimisation algorithms or guaranteeing that a solution is optimal.

A few considerations are important:

- **Convergence is not proof of optimality:** satisfying the configured convergence criteria does not establish that a global or local optimum has been found.
- **Algorithm-dependent behaviour:** convergence and numerical performance depend on the individual optimisation method.
- **Objective function requirements:** the foundations module does not verify that an objective function is continuous, differentiable, convex or well-conditioned.
- **Result metadata:** metadata is stored as supplied and its contents are not independently validated.

Users should interpret optimisation results in the context of the algorithm being used and check that the returned solution is appropriate for the original problem.

## API reference

For complete class and method signatures, parameter descriptions, validation rules, return information, exceptions and usage examples, see the [Optimisation Base API Reference](../api/python/optimisation-base.md).