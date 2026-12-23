# Derivative-free optimisation

This module contains optimisation methods that do not require an analytical gradient. Instead, these algorithms explore the objective function by evaluating candidate solutions and using the results to guide the search.

Derivative-free methods can be useful when derivatives are unavailable, expensive to calculate or unreliable.

## Available methods

The implementation includes several families of derivative-free optimisation algorithms:

- **Random and grid search:** explore candidate solutions through random sampling or structured grids.
- **Nelder–Mead:** uses a simplex of candidate points to search for an improved solution.
- **Simulated annealing:** uses probabilistic acceptance of candidate moves to explore the search space.
- **Differential evolution:** uses population-based mutation and recombination to generate candidate solutions.
- **Particle swarm optimisation:** uses a population of particles that adjust their positions based on individual and collective search information.
- **Genetic algorithm:** evolves a population of candidate solutions through genetic operations.
- **Powell's method:** performs optimisation through successive directional searches.
- **Pattern search:** explores candidate points around the current solution using a pattern of search directions.
- **Hooke–Jeeves:** combines exploratory moves with pattern moves to improve candidate solutions.
- **Gaussian-process Bayesian optimisation:** uses a surrogate model to guide the selection of promising objective evaluations.
- **Golden-section search:** provides a one-dimensional search helper for locating a minimum over an interval.

## Choosing a method

Different algorithms have different requirements and evaluation costs. Population-based methods may require many objective evaluations, while simplex and directional methods follow different local search strategies.

Gaussian-process Bayesian optimisation can be useful when objective evaluations are particularly expensive, because it uses a surrogate model to help select subsequent evaluations.

The appropriate choice depends on the dimensionality of the problem, the cost of evaluating the objective, the available search bounds and the desired balance between exploration and refinement.

## Limitations

Derivative-free methods do not generally guarantee that a global optimum will be found. Their convergence behaviour and sensitivity to configuration settings vary considerably.

Evaluation budgets, search bounds and stopping criteria should be considered when comparing methods.

## API reference

For complete class and method signatures, parameter descriptions, return information, exceptions and usage examples, see the [Derivative-free Optimisation API Reference](../api/python/optimisation-derivative_free.md).