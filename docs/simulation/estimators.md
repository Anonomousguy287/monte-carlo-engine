# Monte Carlo estimators

This module contains the public estimator abstractions and numerical estimation routines used by the Monte Carlo simulation package.

It provides methods for estimating expectations, variances and event probabilities, alongside one- and multi-dimensional integration. It also includes `SequentialMean`, an online accumulator based on Welford's algorithm.

## Available estimators

- **Mean estimation:** Estimates the expected value of a function applied to sampled inputs, including an estimated standard error and normal-approximation confidence interval.
- **Variance estimation:** Estimates the sample variance and its uncertainty using an approximation based on the empirical fourth central moment.
- **Probability estimation:** Estimates event probabilities using indicator observations and a Wilson score confidence interval.
- **One-dimensional integration:** Estimates integrals over finite intervals using uniform Monte Carlo sampling.
- **Multidimensional integration:** Estimates integrals over axis-aligned boxes using uniform sampling across the integration region.
- **Sequential mean:** Maintains an online mean and variance as individual observations or batches are added.

## Sampling and reproducibility

The estimation routines accept a sampler that receives the requested sample count and a NumPy random-number generator.

An optional seed allows the random stream to be reproduced when the same seed and sequence of operations are used.

Functions supplied to the estimators must support the expected vectorised input and return one observation per sampled input.

## Sequential estimation

`SequentialMean` maintains the observation count, running mean and sum of squared deviations without storing the complete observation history.

It can be updated with individual values or batches of observations. Its `result()` method returns an `Estimate` containing the current mean, standard error and confidence interval.

The accumulator does not decide when a simulation should stop. The caller remains responsible for collecting observations and defining the stopping rule.

## Practical considerations and limitations

Monte Carlo estimates are subject to sampling error. Increasing the sample count generally improves precision, but also increases computational cost.

The mean estimator uses the sample standard error and a normal-approximation confidence interval. The variance estimator uses an asymptotic standard-error approximation based on the empirical fourth central moment, which assumes that the underlying distribution has a finite fourth central moment.

Probability estimation uses a Wilson score interval, which is generally more reliable for proportions near zero or one than a simple normal-approximation interval.

Integration estimates rely on uniform sampling over the specified integration region. Their efficiency depends on the integrand and the dimensionality of the integration domain.

`SequentialMean` reports a normal-approximation confidence interval. This may be less appropriate for small sample sizes, and the accumulator does not automatically account for dependence between observations.

## API reference

## API reference

See the [Monte Carlo Estimators API reference](../api/python/simulation-estimators.md)
for complete class and function documentation.