# Numerical optimisation

The optimisation package provides a common interface for deterministic, stochastic, derivative-free and constrained optimisation methods, together with diagnostics.

All optimiser classes use the shared result/configuration abstractions in `base.py` and expose a `minimise(x0)` method. Methods differ in their assumptions, required callbacks, constraints and tuning parameters; consult the individual API pages before selecting an algorithm.

## Modules

- [Base abstractions](base.md) — objective functions, configuration, convergence criteria and results.
- [Gradient-based methods](gradient-based.md) — finite-difference derivatives, gradient descent, adaptive methods and quasi-Newton methods.
- [Derivative-free methods](derivative-free.md) — search, simplex, population-based and surrogate-based methods.
- [Constrained methods](constrained.md) — penalty, barrier, projection, Lagrangian and programming methods.
- [Stochastic methods](stochastic.md) — optimisation under simulation noise and uncertainty.
- [Diagnostics](diagnostics.md) — gradient checks, convergence comparisons and evaluation analysis.
