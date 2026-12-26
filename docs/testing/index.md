# Testing

The repository includes Python and C++ test suites to verify the correctness of the simulation engine, optimisation algorithms and native backend integration.

## Test organisation

Tests are grouped by subsystem:

| Directory / File | Purpose |
|---|---|
| `tests/simulation/` | Simulation, distributions, sampling, estimators, variance reduction, convergence and random walks. |
| `tests/optimisation/` | Optimisation algorithms, constraints, diagnostics and related functionality. |
| `tests/test_backend.py` | Backend selection and configuration. |
| `tests/test_backend_integration.py` | Integration between the Python interface and native C++ backend. |
| `tests/cpp/` | Native C++ unit tests for the C++ implementation. |

Individual test files focus on specific components within these areas.

## Running the Python tests

From the repository root:

```bash
uv sync --extra dev --group dev
uv run pytest
```

This runs the complete Python test suite.

To run a particular subsystem:

```bash
uv run pytest tests/simulation/
uv run pytest tests/optimisation/
```

## Building and running the C++ tests

Configure and build the C++ project:

```bash
cmake -S cpp -B build/cpp
cmake --build build/cpp
```

Run the C++ tests:

```bash
ctest --test-dir build/cpp --output-on-failure
```

The C++ test configuration may require GoogleTest and any additional dependencies specified by the project's CMake configuration.

## Continuous integration

GitHub Actions automatically runs the Python and C++ test suites across the configured Python versions when changes are pushed or pull requests are opened.

This helps ensure that changes do not introduce regressions across the supported environments.