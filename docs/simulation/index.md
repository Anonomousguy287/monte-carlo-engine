# Simulation

The simulation package provides random sampling, probability distributions, Monte Carlo estimators, variance-reduction methods, convergence diagnostics, stochastic-process simulation and parallel utilities.

The pages in this section follow the modules in `src/montecarlo/simulation/`. API details are generated from the source docstrings using `mkdocstrings`.

## Modules

- [Core](core.md) — simulation configuration, random-stream contexts and batching.
- [Estimators](estimators.md) — Monte Carlo estimates, integration and sequential statistics.
- [Distributions](distributions.md) — continuous, discrete, empirical and multivariate distributions.
- [Sampling](sampling.md) — random variate generation and sampling algorithms.
- [Variance reduction](variance-reduction.md) — antithetic variates, control variates and importance sampling.
- [Convergence](convergence.md) — running statistics, confidence intervals and convergence diagnostics.
- [Random walks and stochastic processes](random-walks.md) — random walks, Brownian motion, SDEs and particle transport.
- [Parallel simulation](parallel.md) — batch execution and parallel estimators.

## Reproducibility

Simulation routines use explicit random-number generators or seeds where supported. Prefer passing a seed or a `SimulationContext` when repeatable experiments are required. Python and native C++ random-number streams are not guaranteed to produce identical sequences.
