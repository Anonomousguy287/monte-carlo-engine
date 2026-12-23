# Simulation

The simulation package provides the tools for building, running and analysing Monte Carlo simulations. It includes random-number management, probability distributions, sampling algorithms, statistical estimators, variance-reduction techniques, convergence diagnostics, stochastic-process simulation and parallel execution utilities.

The Python API reference is documented across the modules in `src/montecarlo/simulation/`. Complete class, function, parameter and return-value documentation is generated from the source docstrings using `mkdocstrings`.

## Modules

- [Core](core.md) — simulation configuration, random-number generators, independent random streams and batch iteration.
- [Estimators](estimators.md) — Monte Carlo estimates of means, variances, probabilities and integrals, including sequential statistics.
- [Distributions](distributions.md) — continuous, discrete, empirical and multivariate probability distributions.
- [Sampling](sampling.md) — random variate generation, transformation methods, rejection sampling and Markov chain Monte Carlo.
- [Variance reduction](variance-reduction.md) — antithetic variates, control variates and importance sampling.
- [Convergence and diagnostics](convergence.md) — running statistics, confidence intervals, stability checks, convergence rates and sampling diagnostics.
- [Random walks and stochastic processes](random-walks.md) — discrete random walks, Brownian motion, geometric Brownian motion, SDEs and particle transport.
- [Parallel simulation](parallel.md) — independent random streams, batch execution and parallel estimators.

## Random-number generation and reproducibility

Simulation routines use explicit NumPy random-number generators or seeds where supported. Passing a seed or a `SimulationContext` allows random streams to be managed and experiments to be reproduced, provided the same random operations are performed in the same order.

Independent child streams can be used to separate random-number generation across simulation tasks. This is particularly useful when running batches or parallel simulations.

The package also provides an optional native C++ backend for selected operations. Python and C++ implementations use different random-number streams, so identical seeds do not guarantee identical results across backends. Backend support depends on the individual operation.

## Choosing simulation methods

The appropriate simulation method depends on the problem being studied:

- Use probability distributions and sampling algorithms to generate random observations.
- Use Monte Carlo estimators to estimate expectations, probabilities and integrals.
- Consider variance-reduction methods when standard Monte Carlo sampling is inefficient.
- Use convergence diagnostics to examine estimate stability and sampling behaviour.
- Use stochastic-process routines to model random paths and systems evolving over time.
- Use parallel utilities when workloads can be divided into independent tasks.

## Practical considerations

Monte Carlo methods produce estimates subject to sampling error. Increasing the number of samples can improve precision, but increases computational cost. Variance-reduction techniques and parallel execution can improve efficiency, although their benefits depend on the problem and implementation.

Simulation results also depend on the assumptions of the selected distributions, sampling algorithms and estimators. Convergence diagnostics provide useful evidence about simulation behaviour, but no individual diagnostic guarantees convergence or correctness.

The native C++ backend accelerates selected operations rather than replacing the complete Python simulation package. Python callbacks and unsupported operations continue to execute in Python.

## API reference

The complete Python API reference is available through the individual module pages in the [Python API documentation](../api/python/index.md).