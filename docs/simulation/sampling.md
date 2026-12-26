# Sampling algorithms

This module provides random variate generation and general-purpose sampling algorithms for Monte Carlo simulation.

It includes direct sampling methods, transformation techniques, rejection sampling and Markov chain Monte Carlo algorithms.

## Available algorithms

- **Uniform sampling:** Generates samples over a specified finite interval.
- **Normal sampling:** Generates standard-normal samples using the Box–Muller transform.
- **Exponential sampling:** Generates exponential samples using inverse-transform sampling.
- **Inverse-transform sampling:** Applies a user-supplied inverse cumulative distribution function to uniform variates.
- **Rejection sampling:** Generates samples from a target distribution using a proposal distribution and an acceptance criterion.
- **Metropolis–Hastings:** Generates Markov chain samples using a target log-density and a proposal mechanism.
- **Gibbs sampling:** Generates multivariate samples by sequentially updating coordinates using conditional sampling functions.
- **Multivariate normal sampling:** Generates samples from a multivariate normal distribution using a mean vector and covariance matrix.

## User-supplied callbacks

Some algorithms require user-supplied functions:

- **Inverse transform:** The inverse CDF accepts an array of uniform variates and must return an array with the same shape.
- **Rejection sampling:** The proposal sampler accepts `(size, rng)` and returns a batch of proposals. The target and proposal density functions must return finite, non-negative real scalar values.
- **Metropolis–Hastings:** The proposal sampler accepts `(current_state, rng)`. An optional proposal log-probability callback supports asymmetric proposals.
- **Gibbs sampling:** Each conditional sampler accepts `(current_state, rng)` and returns one finite real scalar for its corresponding coordinate.

The callback requirements are important: incorrect shapes, invalid density values or incompatible return types can cause sampling to fail.

## Markov chain sampling

Metropolis–Hastings and Gibbs sampling generate dependent observations through a Markov chain rather than independent draws.

Both methods support:

- **Burn-in:** Initial iterations discarded before retaining samples.
- **Thinning:** Retaining observations at a specified interval.

Burn-in and thinning affect the returned chain but do not guarantee that it has reached its stationary distribution or that the retained samples are independent.

For Metropolis–Hastings, omitting the proposal log-probability callback assumes a symmetric proposal distribution. Asymmetric proposals require the corresponding Hastings correction.

## Random-number generators and backends

Sampling functions accept NumPy random-number generators where applicable. Supplying a generator allows callers to control random-number generation and reproduce results when the same seed and sequence of operations are used.

The uniform, normal and exponential sampling routines support backend selection where compatible. Python and C++ backends use different random-number streams, so identical seeds do not guarantee identical samples across backends.

## Practical considerations and limitations

Rejection sampling requires a valid envelope constant over the entire target support. An envelope that is too small invalidates the acceptance probabilities. Sampling may also fail to produce enough accepted observations before the iteration limit is reached.

Metropolis–Hastings and Gibbs sampling require suitable target distributions, proposal mechanisms and conditional samplers. Their output depends on chain behaviour, including mixing and convergence. Burn-in and thinning alone do not establish convergence.

Multivariate normal sampling requires a symmetric positive-definite covariance matrix. Positive-semidefinite covariance matrices are not accepted by the current Cholesky validation.

Sampling methods can have very different computational costs and statistical efficiency. The choice of algorithm should reflect the target distribution, available density information and dimensionality of the problem.

## API reference

::: montecarlo.simulation.sampling