# Stochastic optimisation

This module contains algorithms and utilities for optimisation problems where objective evaluations involve randomness or simulation.

Unlike deterministic optimisation, repeated evaluations at the same candidate solution may produce different results. Stochastic optimisation methods account for this uncertainty when estimating objective values and selecting candidate solutions.

The stochastic objective functions used by this module accept both a candidate solution and a NumPy random number generator. This allows algorithms to control random sampling and reuse scenarios where appropriate.

## Available methods

The implementation includes several approaches to stochastic optimisation:

- **Stochastic approximation:** estimates gradients using finite differences with paired random scenarios and diminishing learning rates.
- **Simultaneous perturbation stochastic approximation (SPSA):** estimates all gradient components using two perturbed objective evaluations per iteration.
- **Noisy stochastic gradient descent:** performs gradient-based updates using averaged finite-difference estimates.
- **Sample-average approximation:** optimises an objective averaged over a fixed set of reproducible simulation scenarios.
- **Ranking and selection:** compares candidate solutions using estimated means, standard deviations and standard errors.
- **Response-surface methodology:** fits a second-order polynomial model to observed data and uses it to predict responses.
- **Noisy evolutionary optimisation:** uses an elitist population and Gaussian mutations to search under noisy objective evaluations.
- **Common-random-number comparisons:** pairs simulation scenarios across candidate evaluations to reduce noise in their comparison.
- **Variance-reduced gradients:** provides a control-variate gradient correction and an SVRG-style stochastic gradient method.
- **Robust optimisation:** minimises expected objective value with a penalty for outcome variability.
- **Optimisation under uncertainty:** evaluates candidate solutions over a fixed set of generated scenarios.
- **Bayesian optimisation of simulation objectives:** applies Bayesian optimisation to a sample-average objective using fixed scenario seeds.

## Common random numbers

When common random numbers are used, the same scenarios are paired across candidate evaluations. This can reduce noise in comparisons by making the evaluations more directly comparable.

For example, comparing two candidate solutions using identical simulation scenarios can make differences in their estimated performance easier to distinguish from random variation.

The effectiveness of this approach depends on the objective and the relationship between candidate evaluations.

## Risk-sensitive optimisation

The robust optimisation methods use a risk-adjusted objective:

\[
f_{\mathrm{risk}}(x)
=
\mathbb{E}[f(x)]
+
\lambda\,\sigma(f(x))
\]

where \(\lambda\) controls the penalty applied to variability.

A larger risk weight places greater emphasis on reducing variation in outcomes, rather than minimising the expected objective alone.

## Practical considerations and limitations

Stochastic optimisation results depend on sampling behaviour, random variation and algorithm configuration. Several limitations should be considered:

- **Sampling error:** estimated objective values and gradients are subject to statistical variation. Increasing the number of samples can improve estimates but also increases computational cost.
- **Random-number handling:** reproducibility depends on the random generator supplied to the objective being used consistently. Independent generators or uncontrolled random sources can undermine reproducibility and scenario pairing.
- **Finite-difference gradients:** numerical gradient estimates can be sensitive to the perturbation size and simulation noise.
- **Fixed scenarios:** sample-average approximation and several other methods reuse fixed scenarios during optimisation. This improves consistency between candidate evaluations, but the resulting solution may be sensitive to the selected scenario sample.
- **Risk interpretation:** the robust methods penalise standard deviation. This is a particular measure of variability, not a complete description of downside risk or worst-case performance.
- **Simplified evolutionary search:** the noisy evolutionary method uses Gaussian mutations and a fixed non-improvement stopping rule. It does not provide a general global-optimality guarantee.
- **Response-surface accuracy:** a quadratic response surface may not represent objectives with complex nonlinear behaviour accurately. Its predictions are most useful within a region supported by the training data.
- **Variance-reduction assumptions:** the SVRG-style method is a simulation-oriented finite-difference approximation, not classical finite-sum SVRG with its associated convergence guarantees.
- **Local solutions:** convergence or termination does not establish that a global optimum has been found.
- **Computational cost:** simulation evaluations can dominate the total runtime, particularly when many scenarios or candidate solutions are required.

Results should be interpreted alongside the sample count, random seed, estimated variability and convergence information. Where possible, evaluate promising solutions using additional independent scenarios.

## API reference

For complete class and method signatures, parameter descriptions, return information, exceptions and usage examples, see the [Stochastic Optimisation API Reference](../api/python/optimisation-stochastic.md).