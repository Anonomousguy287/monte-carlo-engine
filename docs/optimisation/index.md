# Numerical optimisation

The optimisation package provides a common interface for deterministic, stochastic, derivative-free and constrained optimisation methods, together with diagnostic tools.

## Common interface

Optimiser classes use the shared result and configuration abstractions defined in `base.py`. The common interface provides a consistent way to configure optimisation procedures and inspect their results.

Optimisation methods generally expose a `minimise(x0)` method, where `x0` represents the initial candidate solution. Individual methods differ in their assumptions, required callbacks, constraints and tuning parameters.

Consult the relevant module documentation and API reference before selecting an algorithm.

## Modules

- [Base abstractions](base.md) — shared objective representations, configuration, convergence criteria and optimisation results.
- [Gradient-based methods](gradient-based.md) — numerical derivatives, gradient descent, adaptive methods and quasi-Newton methods.
- [Derivative-free methods](derivative-free.md) — search, simplex, population-based and surrogate-based optimisation.
- [Constrained methods](constrained.md) — penalty, barrier, projection, Lagrangian and mathematical programming methods.
- [Stochastic methods](stochastic.md) — optimisation under simulation noise and uncertainty.
- [Diagnostics](diagnostics.md) — derivative checks, convergence comparisons and objective evaluation analysis.

## Selecting an approach

The choice of optimisation method depends on the objective function and the structure of the problem.

Consider whether gradients are available, whether evaluations involve randomness, whether constraints must be satisfied and how expensive each objective evaluation is.

The individual module pages describe the available approaches and their practical considerations.