# Monte Carlo estimators

The estimator interface in `estimators.hpp` provides mean and expected-value estimation, probability estimates, sample variance, standard deviation, standard error, covariance, correlation, weighted means, quantiles and medians.

It also includes Monte Carlo estimation of pi, one-dimensional and multidimensional integrals, batch means, confidence intervals and sequential precision estimates.

These routines operate on supplied samples or generate samples from a seed, depending on the function. Refer to the Doxygen entries for exact argument order and assumptions.
