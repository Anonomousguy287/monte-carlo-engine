
# Test Suite

## Overview

This directory contains the automated test suites for Monte Carlo Engine.

The tests check the correctness of the simulation and optimisation functionality, numerical behaviour, backend integration and supported C++ implementations.

The test suite is divided into Python and C++ tests.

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

- **`simulation/`** — Tests sampling, probability distributions, statistical estimation, stochastic processes and related functionality.
- **`optimisation/`** — Tests optimisation algorithms, constraints, convergence behaviour and supporting utilities.
- **`test_backend.py`** — Tests backend validation, selection and dispatch.
- **`test_backend_integration.py`** — Tests integration between the Python API and native C++ implementations.

### C++ Tests

- **`cpp/`** — Contains tests for the native C++ implementation, including numerical routines and supporting functionality.

## Running the Tests

Run commands from the project root with the project environment activated.

### Python Test Suite

Run the complete Python suite:

```bash
python -m pytest
```

Run individual test groups:

```bash
python -m pytest tests/simulation
python -m pytest tests/optimisation
```

Run the backend tests:

```bash
python -m pytest tests/test_backend.py tests/test_backend_integration.py
```

### C++ Test Suite

The native tests are built using CMake and GoogleTest.

On Ubuntu, install the required system dependencies:

```bash
sudo apt install cmake build-essential libgtest-dev
```

Configure and build the C++ project:

```bash
cmake -S cpp -B build/cpp \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build/cpp --parallel
```

Run the registered C++ tests:

```bash
ctest --test-dir build/cpp --output-on-failure
```

### Testing Without the C++ Extension

The Python implementation can be tested independently of the native C++ build.

Tests specifically exercising native functionality require the compiled extension to be available.

## Testing Approach

The test suites cover:

- **Functional correctness:** Checks expected behaviour of implemented operations.
- **Input validation:** Checks invalid arguments and unsupported configurations.
- **Numerical behaviour:** Checks output shapes, finite values and relevant numerical properties.
- **Backend dispatch:** Checks selection between Python and native implementations.
- **Integration:** Checks supported native operations through the public Python interface.
- **Error handling:** Checks how unsupported operations and runtime errors are handled.

## Further Information

See the [Testing Documentation](../docs/testing/index.md) for further details about the project's testing approach.
