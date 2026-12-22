# Convergence and diagnostics

This module provides utilities for examining the behaviour of simulation estimates as sample sizes increase or repeated runs are performed.

It includes cumulative means and variances, standard errors, confidence-interval evolution, running-mean stability checks, empirical convergence-rate estimation, error-versus-sample-size calculations, variance-reduction comparisons, repeatability checks and the classical Gelman–Rubin R-hat diagnostic.

Stability checks and empirical convergence estimates are diagnostics; they should not be interpreted as proofs that a simulation has converged.

::: montecarlo.simulation.convergence
