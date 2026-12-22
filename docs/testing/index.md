# Testing

The repository contains Python tests for simulation, optimisation and backend integration, plus C++ tests for the native implementation.

The tests are organised by subsystem:

- `tests/simulation/` covers simulation core behaviour, distributions, sampling, estimators, variance reduction, convergence, random walks and parallel utilities.
- `tests/optimisation/` covers the optimisation base classes, gradient-based, derivative-free, constrained and stochastic algorithms, plus diagnostics.
- `tests/test_backend.py` and `tests/test_backend_integration.py` cover backend selection and integration.
- `tests/cpp/` contains native C++ unit tests for sampling, distributions, estimators, statistics, convergence, variance reduction, random walks, numerical utilities and parallel operations.

## Run the Python tests

From the repository root:

```bash
uv run pytest
```

## Build and run the C++ tests

Use the project's CMake configuration. For example:

```bash
cmake -S cpp -B build/cpp
cmake --build build/cpp
ctest --test-dir build/cpp --output-on-failure
```

The exact CMake options depend on the repository's `cpp/CMakeLists.txt`. The C++ test suite may require GoogleTest when testing is enabled.
