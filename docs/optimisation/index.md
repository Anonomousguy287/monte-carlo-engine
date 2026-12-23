# Numerical optimisation

The optimisation package provides a collection of numerical methods for minimising objective functions. It includes gradient-based, derivative-free, constrained and stochastic optimisation algorithms, together with shared configuration, result and diagnostic tools.

The package is organised into modules so that you can explore methods according to the type of optimisation problem you need to solve.

## Common interface

The shared abstractions in `base.py` provide a consistent foundation for the optimisation algorithms.

The main components include:

- **OptimisationConfig:** stores common settings such as iteration limits, tolerances, learning rates and random seeds.
- **OptimisationResult:** represents the outcome of an optimisation run, including the candidate solution, objective value, convergence information and optimisation history.
- **ConvergenceCriteria:** provides shared convergence tracking.
- **Optimiser:** defines the base interface for optimisation algorithms.

Many optimiser classes expose a `minimise(x0)` method, where `x0` is the initial candidate solution. The specific arguments, callbacks and requirements depend on the algorithm being used.

## Modules

- [Base abstractions](base.md) — shared objective evaluation, configuration, convergence criteria and optimisation results.
- [Gradient-based methods](gradient-based.md) — numerical differentiation, gradient descent, adaptive learning-rate methods, quasi-Newton methods and other derivative-based algorithms.
- [Derivative-free methods](derivative-free.md) — random and grid search, simplex methods, population-based algorithms and Bayesian optimisation.
- [Constrained methods](constrained.md) — penalty and barrier methods, projection, augmented Lagrangians, mathematical programming and constraint diagnostics.
- [Stochastic methods](stochastic.md) — optimisation with noisy objective evaluations, simulation scenarios, sampling uncertainty and risk-sensitive objectives.
- [Diagnostics](diagnostics.md) — derivative checking, constraint inspection, convergence comparisons and analysis of optimisation behaviour.

## Choosing an optimisation method

The most suitable method depends on the structure of the objective function and the requirements of the problem.

Consider the following when selecting an approach:

- **Gradient availability:** gradient-based methods use derivative information, either calculated numerically or supplied through supported interfaces. Derivative-free methods do not require analytical gradients.
- **Randomness:** stochastic methods are designed for objectives involving simulation noise or random outcomes. For deterministic objectives, the other method families may be more appropriate.
- **Constraints:** use constrained optimisation methods when candidate solutions must satisfy equality or inequality constraints.
- **Evaluation cost:** some methods require many objective evaluations. This is particularly important when each evaluation involves an expensive simulation.
- **Starting points and bounds:** algorithms differ in whether they require an initial candidate, search bounds or a feasible starting point.

The individual module guides describe the available algorithms, their assumptions and their practical limitations. Diagnostic tools can also help assess optimisation behaviour and compare results.

## Practical considerations

Optimisation results should be interpreted in the context of the problem and the algorithm used.

Convergence does not necessarily establish that a global optimum has been found. Results can depend on initial conditions, numerical approximations, algorithm settings and, for stochastic methods, the scenarios used during optimisation.

Where appropriate, validate promising solutions using additional objective evaluations and check that the returned candidate satisfies the original problem requirements.

## API reference

For complete class and function signatures, parameter descriptions, validation rules, return information, exceptions and usage examples, see the [Python optimisation API reference](../api/python/index.md).