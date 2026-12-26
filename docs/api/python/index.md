# Python API reference — complete module index

This reference is organised by the Python source modules. Each module page uses mkdocstrings to render callable signatures, classes, methods, annotations and source docstrings directly from the package. The pages include single-underscore helpers for source transparency; these are internal and are not part of the supported public API unless separately exported and documented.

## Simulation
- [Convergence diagnostics](simulation-convergence.md) — `montecarlo.simulation.convergence`
- [Sampling and random-number generation](simulation-sampling.md) — `montecarlo.simulation.sampling`
- [Parallel simulation](simulation-parallel.md) — `montecarlo.simulation.parallel`
- [Estimators](simulation-estimators.md) — `montecarlo.simulation.estimators`
- [Simulation core](simulation-core.md) — `montecarlo.simulation.core`
- [Probability distributions](simulation-distributions.md) — `montecarlo.simulation.distributions`
- [Random walks and stochastic processes](simulation-random_walks.md) — `montecarlo.simulation.random_walks`
- [Variance reduction](simulation-variance_reduction.md) — `montecarlo.simulation.variance_reduction`

## Optimisation
- [Stochastic optimisation](optimisation-stochastic.md) — `montecarlo.optimisation.stochastic`
- [Gradient-based optimisation](optimisation-gradient_based.md) — `montecarlo.optimisation.gradient_based`
- [Constrained optimisation](optimisation-constrained.md) — `montecarlo.optimisation.constrained`
- [Optimisation base classes and results](optimisation-base.md) — `montecarlo.optimisation.base`
- [Derivative-free optimisation](optimisation-derivative_free.md) — `montecarlo.optimisation.derivative_free`
- [Optimisation diagnostics](optimisation-diagnostics.md) — `montecarlo.optimisation.diagnostics`

## Package infrastructure
- [Backend dispatch](backend-dispatch.md) — `montecarlo._backend`

## How to read a callable entry

- **Signature:** the call form and default values from the source.
- **Parameters:** use the source docstring for the documented meaning and accepted values. If a parameter is not described, that is a documentation gap rather than an invitation to guess.
- **Returns:** the documented return contract and annotation, where supplied.
- **Raises:** documented exceptions, where supplied. Runtime validation may raise additional exceptions; consult implementation and tests where the contract is unclear.
- **Examples:** module guides and usage pages provide task-oriented examples. Not every low-level helper has an independent example; internal helpers are not intended for direct application use.
