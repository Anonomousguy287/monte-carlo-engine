# Stochastic optimisation

This module contains algorithms and utilities for objectives whose evaluations involve randomness or simulation.

The implementation includes stochastic approximation, SPSA, noisy stochastic gradient descent, sample-average approximation, ranking and selection, response-surface methodology, noisy evolutionary optimisation, common-random-number comparisons, variance-reduced gradients, robust optimisation, optimisation under uncertainty and Bayesian optimisation of a seeded simulation objective.

Where common random numbers are used, the same scenarios are paired across candidate evaluations to reduce noise in their comparison. The exact assumptions and sampling behaviour are described in each API entry.

::: montecarlo.optimisation.stochastic
