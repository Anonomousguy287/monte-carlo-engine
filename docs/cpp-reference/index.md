# C++ backend reference

The optional native backend is implemented in C++17 and exposed to Python through pybind11. The Python package remains the primary user-facing API; native implementations are available for selected simulation and statistical operations.

This reference follows the headers in `cpp/include/montecarlo/` and the bindings in `cpp/bindings.cpp`.

## Components

- [Random number generation](random.md)
- [Sampling](sampling.md)
- [Estimators](estimators.md)
- [Distributions](distributions.md)
- [Statistics](statistics.md)
- [Variance reduction and importance sampling](variance-reduction.md)
- [Convergence diagnostics](convergence.md)
- [Parallel execution](parallel.md)
- [Stochastic processes](random-walks.md)
- [Numerical utilities](numerical-utils.md)
- [Python bindings](bindings.md)
- [Build and test](build-and-test.md)

The detailed C++ symbol reference is generated separately by Doxygen from the documented headers and source files.

To generate and view the reference locally, follow the [C++ API documentation guide](../cpp.md).