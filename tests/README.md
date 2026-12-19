# Test Suite

## Overview

This directory contains the automated test suites for the Monte Carlo Engine.

The tests verify the correctness of the library's simulation and optimisation functionality, backend integration, numerical behaviour and supported C++ implementations.

The test suite is divided into Python and C++ tests, allowing the different components of the library to be tested independently.

## Test Structure

```text
tests/
├── cpp/
├── optimisation/
├── simulation/
├── test_backend.py
└── test_backend_integration.py
```

### Python Tests

- **`simulation/`** — Tests Monte Carlo sampling, probability distributions, statistical estimation, stochastic processes and related simulation functionality.
- **`optimisation/`** — Tests numerical optimisation algorithms, constraints, convergence behaviour and optimisation utilities.
- **`test_backend.py`** — Tests backend validation, selection and dispatch behaviour.
- **`test_backend_integration.py`** — Tests integration between the Python API and native C++ implementations.

### C++ Tests

- **`cpp/`** — Contains tests for the native C++ implementation, including numerical routines and supporting functionality.

## Running the Tests

### Python Test Suite

Run the Python tests from the project root:

```bash
pytest
```

To run a specific test directory:

```bash
pytest tests/simulation
pytest tests/optimisation
pytest tests/cpp
```

To run the backend tests:

```bash
pytest tests/test_backend.py tests/test_backend_integration.py
```

### C++ Test Suite

The C++ tests are built through CMake.

After configuring and building the C++ project, run:

```bash
ctest --test-dir build/cpp --output-on-failure
```

This executes the registered C++ tests and reports any failures.

### Testing Without the C++ Extension

The Python implementation is designed to remain usable without the compiled extension.

Python tests can be run independently of the native C++ build. Tests that specifically require native functionality depend on the extension being available.

## Testing Approach

The test suites cover several aspects of the library:

- **Functional correctness:** Checks that implemented operations produce expected results.
- **Input validation:** Checks handling of invalid arguments and unsupported configurations.
- **Numerical behaviour:** Checks output shapes, finite values and numerical properties where applicable.
- **Backend dispatch:** Checks selection between Python and native implementations.
- **Integration:** Checks that supported native operations work through the public Python interface.
- **Error handling:** Checks that unsupported operations and runtime errors are handled appropriately.

## Current Test Coverage

The project includes separate Python and C++ test suites.

Previously reported test results:

- Python: 1,574 tests passed.
- C++: 315 tests passed.

These results represent the reported test runs during development and are not a guarantee that every future change will pass without regression.

## Purpose

The test suite supports development and maintenance by checking the behaviour of the library as new functionality is introduced.

Testing is intended to help identify regressions, verify numerical behaviour and maintain consistency between the Python interface and supported native implementations.