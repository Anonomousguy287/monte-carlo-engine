# Architecture

## 1. Overview

Monte Carlo Engine is a Python library for Monte Carlo simulation and numerical optimisation, with an optional C++ backend for selected computational operations.

The library is built around a Python-facing API. Users interact with the Python modules, while backend selection and communication with native C++ implementations are handled internally.

The main components are:

- **Python API:** Provides the public interface, simulation functionality and optimisation algorithms.
- **Backend dispatcher:** Selects between Python and C++ implementations when compatible native implementations are available.
- **C++ core:** Implements selected computational operations in C++.
- **pybind11 bindings:** Expose native C++ functionality to Python.
- **Test suites:** Validate Python functionality and native C++ implementations.

The C++ backend is optional. The library remains usable through its Python implementation when the native extension is unavailable.

## 2. Python API and Package Structure

The package is organised into two primary functional areas: simulation and optimisation.

### Simulation

The simulation module provides functionality for:

- Random number generation and sampling.
- Probability distributions.
- Monte Carlo estimators and numerical integration.
- Variance reduction techniques.
- Convergence analysis and diagnostics.
- Random walks and stochastic processes.
- Batch and parallel simulation.

### Optimisation

The optimisation module provides numerical optimisation methods, including:

- Gradient-based optimisation.
- Derivative-free optimisation.
- Constrained optimisation.
- Stochastic optimisation.
- Optimisation diagnostics and convergence analysis.

### Public API

The package-level `montecarlo/__init__.py` exposes selected classes and functions from the internal modules.

This provides a consistent import interface without requiring users to know the internal package structure.

For example:

```python
from montecarlo import (
    uniform,
    normal,
    estimate_mean,
    GradientDescent,
)

samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
)

result = estimate_mean(samples)
```

The public API remains Python-based regardless of which computational backend is selected.

## 3. Python and C++ Integration

The C++ backend is implemented as a native Python extension using pybind11.

The main project components are:

| Component | Responsibility |
|---|---|
| `cpp/include/` | C++ header files and declarations |
| `cpp/src/` | C++ implementations |
| `cpp/bindings.cpp` | Python bindings for native functionality |
| `src/montecarlo/_cpp/` | Package location for the compiled extension |
| `src/montecarlo/_backend.py` | Backend selection and dispatch |

The extension is compiled as `_core` and imported internally by the Python backend dispatcher.

### Backend Dispatch

The `_backend.py` module centralises backend selection through `dispatch()`.

Python functions provide the main implementation and, where a compatible native implementation exists, a C++ adapter.

The dispatcher supports three backend options:

- **`auto`:** Uses a compatible C++ adapter when available; otherwise uses Python.
- **`python`:** Always executes the Python implementation.
- **`cpp`:** Requires a compatible native implementation and raises an error if one is unavailable.

Native adapters handle differences between Python and C++ interfaces. This allows the Python API to maintain its expected argument conventions, return types and NumPy integration.

Operations involving Python callbacks remain on the Python implementation where no compatible native adapter exists.

If a native implementation raises an exception during execution, the exception is propagated rather than silently falling back to Python.

### Native Extension Availability

The C++ extension is optional. The backend module attempts to import `_core` and records whether the extension loaded successfully.

This allows the package to operate in Python-only environments without requiring the native extension to be installed.

## 4. Native Build Process

The C++ backend is built separately using CMake.

The build configuration:

- Requires CMake 3.18 or newer.
- Uses the C++17 standard.
- Requires Python development components.
- Uses pybind11 to create the Python extension.
- Uses GoogleTest for the native C++ test suite when testing is enabled.

The `_core` extension is compiled from `bindings.cpp` and the implementation files in `cpp/src/`. Header files are included from `cpp/include/`.

The compiled extension is placed in:

```text
src/montecarlo/_cpp/
```

### Building the Extension

The following commands configure and build the native extension:

```bash
cmake -S cpp -B build/cpp \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

cmake --build build/cpp
```

The Python environment used for configuration must have pybind11 installed.

### Running C++ Tests

The native C++ test suite uses GoogleTest and is integrated with CTest.

After configuring and building the project with testing enabled, run:

```bash
ctest --test-dir build/cpp --output-on-failure
```

CMake can also be configured with `-DBUILD_TESTING=OFF` to build the extension without the C++ test target.

### Python Package Installation

The Python package uses setuptools as its build backend, with package discovery configured under `src/`.

Project dependencies and optional development dependencies are declared in `pyproject.toml`.

The CMake build is separate from the setuptools package build. Installing the Python package does not, by itself, compile the C++ extension.

## 5. Testing Architecture

The project maintains separate Python and C++ test suites.

### Python Tests

The Python tests use pytest and cover simulation, optimisation, backend dispatch and integration behaviour.

They validate the public Python API, numerical behaviour, argument validation and backend selection.

### C++ Tests

The C++ tests use GoogleTest and cover the native implementation independently.

They are compiled through the `cpp_tests` target and executed through CTest.

The separate test suites allow the Python interface and native implementations to be tested independently.

## 6. Design Decisions

Several design decisions guide the organisation of the project.

**Python remains the public interface.**

Users interact with the same Python API regardless of whether an operation executes in Python or C++. Application code does not need to interact directly with native bindings.

**The C++ backend is optional.**

A Python-only installation remains functional. Native functionality provides an additional implementation rather than being a requirement for using the package.

**Backend selection is centralised.**

Backend selection and dispatch are handled by `_backend.py`, avoiding duplicated selection logic across simulation modules.

**Native adapters preserve Python API behaviour.**

Python and C++ implementations do not always have identical interfaces. Adapters handle differences in arguments, random-number generation and output formats.

**Unsupported native operations remain in Python.**

The presence of a C++ extension does not imply that every operation has a native implementation. The dispatcher selects C++ only when a compatible adapter is available.

**Simulation and optimisation remain separate modules.**

The package keeps simulation functionality distinct from numerical optimisation while exposing both through a unified Python interface.

## 7. Current Limitations

The C++ backend currently supports selected simulation operations rather than the entire public API.

Some operations rely on Python-specific functionality, including callback-driven algorithms and interfaces without compatible native adapters. These remain Python-based.

The optimisation module currently uses the Python implementation.

The Python and C++ backends also use different random-number generator implementations. Reproducibility is supported within each backend for a fixed seed or state, but identical random sequences across Python and C++ are not guaranteed.

Native support can be expanded over time while retaining the existing Python-facing interface.