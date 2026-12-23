# Stochastic optimisation

This module contains algorithms and utilities for optimisation problems where objective evaluations involve randomness or simulation.

Unlike deterministic optimisation, repeated evaluations at the same candidate solution may produce different results. Stochastic optimisation methods account for this uncertainty when estimating objective values and selecting candidate solutions.

## Available methods

The implementation includes:

- **Stochastic approximation:** updates candidate solutions using noisy estimates of the objective or its derivatives.
- **Simultaneous perturbation stochastic approximation (SPSA):** estimates gradient information using simultaneous perturbations.
- **Noisy stochastic gradient descent:** performs gradient-based updates when gradient information is affected by noise.
- **Sample-average approximation:** estimates an objective using an average over sampled scenarios.
- **Ranking and selection:** compares candidate solutions under uncertainty.
- **Response-surface methodology:** uses an approximate model to guide optimisation.
- **Noisy evolutionary optimisation:** adapts evolutionary search methods to noisy objective evaluations.
- **Common-random-number comparisons:** pairs scenarios across candidate evaluations to reduce noise in their comparison.
- **Variance-reduced gradients:** uses variance-reduction techniques to improve gradient estimates.
- **Robust optimisation:** considers performance under uncertainty and variation in problem conditions.
- **Optimisation under uncertainty:** provides methods for problems where uncertain inputs influence the objective.
- **Bayesian optimisation of seeded simulation objectives:** uses a Bayesian optimisation approach with a seeded simulation objective.

## Common random numbers

When common random numbers are used, the same scenarios are paired across candidate evaluations. This can reduce the noise in comparisons by making the evaluations more directly comparable.

The effectiveness of this approach depends on the objective and the relationship between candidate evaluations.

## Practical considerations

Stochastic optimisation results depend on sampling behaviour, random variation and algorithm configuration. A candidate solution that performs well in one set of scenarios may not perform equally well under another.

The number of samples, random seed handling and evaluation strategy should therefore be considered when interpreting results.

## API reference

For complete class and method signatures, parameter descriptions, return information, exceptions and usage examples, see the [Stochastic Optimisation API Reference](../api/python/optimisation-stochastic.md).