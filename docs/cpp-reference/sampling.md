# Sampling

Sampling functions are declared in `sampling.hpp`. The native API includes uniform, normal, exponential, binomial and Poisson samples, inverse-transform sampling, sampling without replacement and multidimensional sampling helpers.

Many sampling functions provide seeded overloads; others accept a `RandomNumberGenerator` by reference so callers can manage a stream across operations.

Input validation and distribution parameter conventions are defined by the corresponding function implementations and declarations. Consult Doxygen for exact signatures.
