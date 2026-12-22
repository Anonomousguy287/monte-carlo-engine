# Variance reduction

This module provides estimators that aim to reduce Monte Carlo estimator variance without simply increasing the number of samples.

The implemented approaches include antithetic uniform variates, control variates and importance sampling. Their effectiveness depends on the problem, the quality of the auxiliary variable or proposal distribution, and the assumptions satisfied by the estimator.

::: montecarlo.simulation.variance_reduction
