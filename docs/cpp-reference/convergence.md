# Convergence diagnostics

`convergence.hpp` provides running-mean and running-variance histories, convergence histories, error-versus-sample-size data, confidence-interval widths, empirical convergence-rate estimation, repeatability checks and a precision-based stopping sample-size calculation.

The result structures `ConvergencePoint` and `ErrorPoint` hold data for plotting or further analysis.

These routines provide numerical diagnostics. A stable-looking estimate or a precision threshold is not, by itself, proof that a model or estimator is correct.
