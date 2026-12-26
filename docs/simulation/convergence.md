# Convergence and diagnostics

This module provides utilities for examining the behaviour of Monte Carlo simulation estimates as sample sizes increase or repeated runs are performed.

It helps assess whether estimates are stabilising, how estimation error changes with sample size and whether different simulation methods produce consistent results.

## Available diagnostics

The module includes:

- **Cumulative statistics:** Running means, sample variances and standard errors.
- **Confidence intervals:** Evolution of normal-approximation confidence interval bounds as observations accumulate.
- **Stability checks:** Heuristic comparisons of consecutive observation windows to identify stabilising running means.
- **Convergence-rate analysis:** Empirical estimation of convergence rates using log-log regression.
- **Error analysis:** Absolute estimation error at selected sample sizes.
- **Variance comparisons:** Comparison of sample variances across different estimation methods.
- **Repeatability checks:** Verification that repeated simulation results agree within numerical tolerances.
- **Gelman–Rubin diagnostic:** Classical R-hat calculation for comparing multiple Markov chain samples.

## Practical considerations and limitations

Convergence diagnostics provide evidence about simulation behaviour, but no individual diagnostic proves that a simulation has converged.

Running statistics depend on the ordering and assumptions of the observations. Standard errors and normal-approximation confidence intervals rely on assumptions that may not hold for dependent or strongly non-normal samples.

The running-mean stability check is a heuristic based on two consecutive windows. Similar window means do not rule out bias or establish statistical convergence.

Empirical convergence rates depend on the supplied error measurements and the suitability of a power-law approximation. Variance comparisons measure dispersion, not bias, and should be interpreted alongside the accuracy of the estimates.

The Gelman–Rubin function implements the classical, unsplit R-hat statistic rather than modern split-R-hat variants. It should be considered alongside other sampling diagnostics.

## API reference

::: montecarlo.simulation.convergence