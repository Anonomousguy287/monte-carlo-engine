# Monte Carlo estimators

This module contains the public estimator abstractions and numerical estimation routines.

The API includes mean, variance and probability estimation, one- and multi-dimensional integration, and `SequentialMean`, an online accumulator based on Welford's algorithm. The sequential accumulator does not decide when a simulation should stop; the caller controls the stopping rule.

::: montecarlo.simulation.estimators
