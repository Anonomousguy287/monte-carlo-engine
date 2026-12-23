# Constrained optimisation

This module implements optimisation methods for problems where the solution must satisfy equality constraints, inequality constraints, or both.

Constrained optimisation is useful when a candidate solution must meet specific requirements in addition to minimising or maximising an objective function.

## Constraint conventions

The package uses the following conventions:

- **Inequality constraints:** \(g(x) \leq 0\)
- **Equality constraints:** \(h(x) = 0\)

These conventions determine how constraints are evaluated by the optimisation methods.

Some algorithms, particularly logarithmic barrier methods, require an initial point that strictly satisfies the inequality constraints.

## Available methods

The module includes several approaches to constrained optimisation:

- **Penalty methods:** quadratic penalties incorporate constraint violations into the objective function.
- **Logarithmic barriers:** discourage solutions from approaching or crossing inequality constraint boundaries.
- **Interior-point methods:** seek feasible solutions while maintaining progress within the feasible region.
- **Augmented Lagrangians:** combine penalty terms with Lagrange multiplier estimates.
- **Projected gradient descent:** applies gradient updates followed by projection towards the feasible region.
- **Active-set approximation:** estimates which constraints are active at the solution.
- **KKT residual evaluation:** evaluates residuals associated with the Karush–Kuhn–Tucker optimality conditions.
- **Sequential quadratic programming:** provides a simplified SQP implementation.
- **Linear programming:** provides an interface for linear objective and constraint problems.
- **Quadratic programming:** provides an interface for quadratic objective problems.
- **Convex optimisation:** provides an interface for supported convex optimisation problems.

## Limitations and practical considerations

The appropriate method depends on the objective function, constraint structure and feasibility of the starting point.

The implementations have some important assumptions and limitations:

- **Constraint conventions:** Inequality constraints use \(g(x) \leq 0\), while equality constraints use \(h(x) = 0\).
- **Strict feasibility:** `BarrierMethod` and `InteriorPointMethod` require a strictly feasible starting point.
- **Linear and quadratic programming:** `LinearProgramming` and `QuadraticProgramming` use logarithmic barrier methods rather than specialised simplex or quadratic programming solvers.
- **Active-set approximation:** `ActiveSetMethod` is an approximation, not a full classical active-set implementation.
- **SQP approximation:** `SequentialQuadraticProgramming` uses a simplified BFGS update.
- **Convexity assumption:** `ConvexOptimisation` does not verify that the objective function is convex. Convexity must be established by the user.

These implementations demonstrate numerical optimisation techniques and do not provide general-purpose convergence or optimality guarantees for every problem.

Results should therefore be checked against the original objective and constraints, particularly when working with difficult or poorly conditioned problems.

## API reference

For complete class and method signatures, parameter descriptions, return information, exceptions and usage examples, see the [Constrained Optimisation API Reference](../api/python/optimisation-constrained.md).