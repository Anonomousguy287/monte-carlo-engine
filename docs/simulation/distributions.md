# Probability distributions

This module defines distribution interfaces and concrete probability distributions for Monte Carlo simulation. It includes continuous and discrete families, multivariate normal sampling, empirical distributions and Gaussian kernel density estimation.

Distribution objects provide a consistent interface for sampling and accessing statistical properties. Depending on the distribution, they also support probability density functions (PDFs), probability mass functions (PMFs) and cumulative distribution functions (CDFs).

## Available distributions

### Continuous distributions

The module provides:

- **Uniform:** Constant density over a finite interval.
- **Normal:** Gaussian distribution parameterised by its mean and standard deviation.
- **Exponential:** Waiting-time distribution parameterised by its scale.
- **Gamma:** Flexible positive-valued distribution parameterised by shape and scale.
- **Beta:** Distribution supported on the interval [0, 1].
- **Lognormal:** Distribution for positive-valued variables whose logarithm is normally distributed.
- **Weibull:** Flexible distribution commonly used in reliability and lifetime modelling.
- **Chi-squared:** Distribution parameterised by its degrees of freedom.
- **Student's t:** Symmetric distribution with heavier tails than the normal distribution for finite degrees of freedom.
- **Multivariate normal:** Multidimensional Gaussian distribution defined by a mean vector and covariance matrix.

### Discrete distributions

- **Binomial:** Models the number of successes in a fixed number of Bernoulli trials.
- **Poisson:** Models event counts using a non-negative rate parameter.

### Data-driven distributions

- **Empirical:** Represents observed data using its empirical distribution.
- **Gaussian KDE:** Estimates a continuous density from observations using Gaussian kernels.

## Sampling and random-number generators

Distribution objects provide a `sample` method that accepts a sample size and an optional NumPy random-number generator.

Supplying a `numpy.random.Generator` allows callers to control random-number generation and reproduce sampling sequences when the same generator state and sequence of operations are used.

Some distributions support the optional native C++ backend for selected operations. Others remain Python-only. Backend availability and support depend on the individual operation.

## Practical considerations and limitations

Distribution parameters are validated when objects are constructed. Invalid parameters, incompatible dimensions and unsupported operations can raise exceptions.

Not every distribution supports every operation. For example, the multivariate normal CDF is not implemented because it requires numerical integration. Some data-driven distributions provide empirical or estimated quantities rather than closed-form theoretical properties.

The empirical distribution and Gaussian KDE depend on the supplied observations. KDE results also