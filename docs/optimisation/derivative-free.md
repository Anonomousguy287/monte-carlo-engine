# Derivative-free optimisation

This module implements optimisation methods that do not require analytical gradients. Instead, these algorithms explore the objective function by evaluating candidate solutions and using the results to guide the search.

Derivative-free methods are useful when derivatives are unavailable, expensive to calculate or unreliable.

## Available methods

The implementation includes several families of derivative-free optimisation algorithms:

- **Random search:** samples candidate solutions randomly within specified bounds and retains the best result.
- **Grid search:** evaluates a regular grid of candidate solutions across the specified search bounds.
- **Nelder–Mead:** uses a simplex of candidate points and reflection, expansion, contraction and shrink operations to search for an improved solution.
- **Simulated annealing:** uses probabilistic acceptance of candidate moves, with a gradually decreasing temperature, to explore the search space.
- **Differential evolution:** uses population-based mutation and recombination to generate and improve candidate solutions.
- **Particle swarm optimisation:** uses a population of particles that adjust their positions based on individual and collective search information.
- **Genetic algorithm:** evolves a population of candidate solutions through selection, crossover and mutation.
- **Powell's method:** performs optimisation through successive directional searches using a golden-section line search.
- **Pattern search:** explores candidate points along coordinate directions and reduces its search step when no improvement is found.
- **Hooke–Jeeves:** combines exploratory moves with pattern moves to improve candidate solutions.
- **Bayesian optimisation:** uses a Gaussian Process surrogate model and an acquisition rule to guide subsequent objective evaluations.
- **CMA-ES:** uses covariance matrix adaptation and an evolving step size to guide population-based search.

The module also provides `minimize_scalar_along_direction`, a golden-section search helper for searching along a specified direction.

## Choosing a method

Different algorithms have different requirements and evaluation costs.

- **Random and grid search** provide straightforward ways to explore bounded search spaces. Grid search can become particularly expensive as the number of dimensions increases.
- **Nelder–Mead, Powell's method, pattern search and Hooke–Jeeves** use local search strategies and can be useful when population-based exploration is unnecessary.
- **Simulated annealing** introduces probabilistic exploration that can allow the search to move away from locally improving candidates.
- **Differential evolution, particle swarm optimisation, genetic algorithms and CMA-ES** use populations to explore the search space.
- **Bayesian optimisation** can be useful when objective evaluations are expensive, as its surrogate model helps select promising points to evaluate.

The appropriate choice depends on the problem's dimensionality, objective evaluation cost, available bounds and desired balance between exploration and refinement.

## Limitations and practical considerations

Derivative-free methods do not generally guarantee that a global optimum will be found. Their convergence behaviour and sensitivity to configuration settings vary between algorithms.

Some important considerations apply:

- **Search bounds:** `RandomSearch`, `GridSearch`, `DifferentialEvolution`, `ParticleSwarmOptimisation`, `GeneticAlgorithm` and `BayesianOptimisation` require search bounds. Other methods in the module operate from an initial point without imposing bounds.
- **Evaluation cost:** population-based methods and grid search can require many objective evaluations. Grid search becomes particularly expensive as dimensionality increases.
- **Local search behaviour:** methods such as Nelder–Mead, Powell's method, pattern search and Hooke–Jeeves can be sensitive to the initial point and may converge to local solutions.
- **Stochastic behaviour:** randomised methods use NumPy random number generators. Supplying a seed through the optimisation configuration makes their random sampling reproducible under the same environment and execution conditions.
- **Convergence interpretation:** convergence flags are based on algorithm-specific stopping conditions. They do not prove that a global or local optimum has been found.
- **Bayesian optimisation:** the implementation uses a NumPy-based Gaussian Process with a Matérn 5/2 kernel and a fixed acquisition rule. It does not provide a general-purpose Bayesian optimisation framework.
- **CMA-ES:** the implementation includes numerical safeguards for covariance and step-size updates, but these do not guarantee convergence for every objective.

Evaluation budgets, search bounds, initial points and stopping criteria should be considered when selecting and comparing methods.

## API reference

For complete class and method signatures, parameter descriptions, return information, exceptions and usage examples, see the [Derivative-free Optimisation API Reference](../api/python/optimisation-derivative_free.md).