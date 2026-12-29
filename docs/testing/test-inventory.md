# Test Inventory

This page provides an overview of the test suites in the repository. Tests are organised by subsystem, with each entry describing the main functionality covered rather than listing individual test cases.

## Python Tests

### Simulation

| Test file | Coverage |
|---|---|
| `tests/simulation/test_core.py` | Shared simulation infrastructure, including configuration, simulation context and batch iteration. |
| `tests/simulation/test_sampling.py` | Random sampling methods, including uniform, normal, exponential, inverse transform, rejection, multivariate and Markov chain sampling. |
| `tests/simulation/test_distributions.py` | Continuous and discrete probability distributions, empirical distributions, kernel density estimation, distribution properties and Python/C++ distribution behaviour. |
| `tests/simulation/test_estimators.py` | Monte Carlo estimation of means, probabilities, variances and integrals, including sequential estimation and confidence intervals. |
| `tests/simulation/test_variance_reduction.py` | Antithetic variates, control variates and importance sampling estimation. |
| `tests/simulation/test_convergence.py` | Running statistics, confidence intervals, convergence rates, repeatability, precision checks and convergence diagnostics. |
| `tests/simulation/test_random_walks.py` | Discrete random walks, Brownian motion, geometric Brownian motion, particle transport and stochastic differential equation solvers. |
| `tests/simulation/test_parallel.py` | Parallel Monte Carlo operations, including parallel sampling, mean and pi estimation, batch execution, random generator management, backend selection and execution behaviour. |

### Optimisation

| Test file | Coverage |
|---|---|
| `tests/optimisation/test_base.py` | Shared optimisation interfaces, configuration, convergence criteria, result objects and objective evaluation. |
| `tests/optimisation/test_gradient_based.py` | Gradient-based optimisation algorithms, including gradient descent variants, quasi-Newton methods and numerical derivatives. |
| `tests/optimisation/test_derivative_free.py` | Derivative-free algorithms, including Nelder-Mead, Powell, differential evolution, genetic algorithms and particle swarm optimisation. |
| `tests/optimisation/test_constrained.py` | Constrained optimisation methods, constraint handling, projection, penalty methods and optimality conditions. |
| `tests/optimisation/test_stochastic.py` | Stochastic and uncertainty-aware optimisation methods, including SPSA, noisy optimisation, sample average approximation and variance-reduced methods. |
| `tests/optimisation/test_diagnostics.py` | Optimisation diagnostics, numerical gradients, stability checks, convergence comparisons and hyperparameter analysis. |

### Backend Integration

| Test file | Coverage |
|---|---|
| `tests/test_backend.py` | Backend availability, validation, selection and dispatch behaviour. |
| `tests/test_backend_integration.py` | Integration between the Python API and native C++ adapters, including Python fallback, native execution, input handling and error propagation. |

## C++ Tests

The native C++ test suite uses GoogleTest to verify the functionality, input validation and numerical behaviour of the compiled implementation.

| Test file | Coverage |
|---|---|
| `tests/cpp/test_random.cpp` | Random number generation, reproducibility, sampling, permutations, shuffling, generator state and random stream management. |
| `tests/cpp/test_sampling.cpp` | Uniform, normal, exponential, binomial and Poisson sampling, alongside inverse transform, rejection, weighted, stratified and multivariate sampling. |
| `tests/cpp/test_distributions.cpp` | Probability distribution functions, cumulative distribution functions, moments, discrete distributions and parameter validation. |
| `tests/cpp/test_estimators.cpp` | Mean estimation, Monte Carlo integration, expected values, event probabilities, sample statistics, confidence intervals and sequential estimation. |
| `tests/cpp/test_statistics.cpp` | Variance, standard deviation, standard error, confidence intervals, online accumulation, covariance, correlation and quantiles. |
| `tests/cpp/test_convergence.cpp` | Running statistics, confidence intervals, convergence rates, repeatability and precision-based stopping criteria. |
| `tests/cpp/test_variance_reduction.cpp` | Antithetic variates, control variates, importance sampling, effective sample size and stratified sampling. |
| `tests/cpp/test_control_variates.cpp` | Control variate estimates, supplied coefficients, known control means and input validation. |
| `tests/cpp/test_importance_sampling.cpp` | Weighted estimates, weight validation and importance sampling input handling. |
| `tests/cpp/test_importance_diagnostics.cpp` | Effective sample size, normalised weights, maximum normalised weight and importance weight validation. |
| `tests/cpp/test_random_walks.cpp` | Discrete and multidimensional random walks, Brownian motion, geometric Brownian motion, particle transport and stochastic differential equation solvers. |
| `tests/cpp/test_parallel.cpp` | Thread-pool lifecycle and execution, parallel workloads, random generation, batch operations, reductions and parallel estimators. |
| `tests/cpp/test_numerical_utils.cpp` | Numerical validation, finite-value checks, compensated summation and compensated mean calculations. |

## Test Coverage

Across the Python and C++ suites, testing focuses on:

- Functional correctness of implemented operations.
- Input validation and error handling.
- Numerical accuracy and expected statistical behaviour.
- Reproducibility and random-number generation.
- Python/C++ backend selection, dispatch and fallback.
- Native binding behaviour and supported input formats.
- Parallel execution, thread-pool behaviour and random stream management.

For dependency installation and instructions on running the test suites, see the [Testing Guide](index.md).
