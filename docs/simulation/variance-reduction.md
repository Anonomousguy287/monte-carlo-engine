# Variance reduction

This module provides estimators that aim to reduce Monte Carlo estimator variance without simply increasing the number of samples.

The implemented approaches include antithetic uniform variates, control variates and importance sampling. Each method uses a different strategy to improve estimation efficiency.

## Available methods

### Antithetic variates

`estimate_antithetic_uniform` generates complementary uniform samples, pairing each value \(u\) with \(1-u\).

Both values are transformed and evaluated, and the estimator uses the average of each pair. This can reduce variance when the paired observations are negatively correlated.

The total sample count must be even, and the reported standard error is calculated across the pair averages.

### Control variates

`estimate_control_variates` uses an auxiliary variable with a known expectation to adjust the original observations.

The adjustment coefficient is estimated from the main sample or from a separate pilot sample when `pilot_samples` is provided.

The method is most effective when the control variable is strongly correlated with the quantity being estimated.

### Importance sampling

`estimate_importance_sampling` draws observations from a proposal distribution rather than directly from the target distribution.

Each observation is weighted by the ratio of the target density to the proposal density. This allows sampling effort to be concentrated in regions that contribute more strongly to the expectation.

The proposal distribution must have sufficient support wherever the target density is positive.

## Backend support

The estimators accept a backend selection of `auto`, `python` or `cpp`.

Native C++ support is used for selected operations, including antithetic sample generation, control-variate coefficient estimation and importance-weight calculation. The supplied Python functions and samplers are still evaluated through Python.

Unsupported native operations raise an error when the C++ backend is explicitly requested.

## Practical considerations and limitations

Variance reduction is problem-dependent. None of these methods guarantees lower variance for every objective or choice of parameters.

Antithetic variates are most effective when complementary samples produce negatively correlated function evaluations. Positive correlation can reduce or eliminate the benefit.

Control variates require a known control expectation. Their effectiveness depends on the correlation between the control and the original function. Estimating the adjustment coefficient from the main sample can also introduce dependence between the coefficient and adjusted observations; a separate pilot sample provides an alternative.

Importance sampling can become unstable when proposal densities are very small in regions where target densities are significant. This produces large weights and potentially high estimator variance. A proposal distribution with inadequate support is invalid.

All three methods report normal-approximation confidence intervals based on the resulting observations. Heavy-tailed or highly variable observations can make these intervals unreliable.

## API reference

::: montecarlo.simulation.variance_reduction