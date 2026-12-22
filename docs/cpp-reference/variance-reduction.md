# Variance reduction and importance sampling

The native variance-reduction components are declared across `variance_reduction.hpp`, `control_variates.hpp`, `importance_sampling.hpp` and `importance_diagnostics.hpp`.

Implemented techniques include antithetic sampling, control-variate estimation and beta estimation, importance weights and normalisation, effective sample size, maximum normalised weight, stratified samples, and common-random-number comparisons.

Importance-sampling diagnostics help assess weight concentration. A large maximum normalised weight or low effective sample size can indicate that estimates are dominated by relatively few observations.
