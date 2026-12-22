# Derivative-free optimisation

This module contains optimisation methods that do not require an analytical gradient.

The implementation includes random and grid search, Nelder–Mead, simulated annealing, differential evolution, particle swarm optimisation, a genetic algorithm, Powell's method, pattern search, Hooke–Jeeves and Gaussian-process Bayesian optimisation, plus a one-dimensional golden-section search helper.

Derivative-free methods can be useful when derivatives are unavailable, expensive or unreliable. Their evaluation budgets and convergence behaviour vary substantially.

::: montecarlo.optimisation.derivative_free
