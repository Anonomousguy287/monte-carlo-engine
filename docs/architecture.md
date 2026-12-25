# Architecture

## Overview

Monte Carlo Engine is a Python library for Monte Carlo simulation and numerical optimisation, with an optional C++ backend for selected computational operations.

The Python API is the primary interface. Users interact with Python modules, while backend selection and communication with native C++ implementations are handled internally.

The main components are:

- **Python API:** Public interface, simulation functionality and optimisation algorithms.
- **Backend dispatcher:** Selects Python or C++ implementations when a compatible native adapter is available.
- **C++ core:** Native implementations of selected computational operations.
- **pybind11 bindings:** Expose native C++ functionality to Python.
- **Test suites:** Validate Python functionality, native implementations and their integration.

The C++ backend is optional. The library remains usable through its Python implementation when the native extension is unavailable.

## Python API and Package Structure

The package is organised around two main functional areas: simulation and optimisation.

### Simulation

The simulation module provides functionality for random sampling and probability distributions, Monte Carlo estimation and numerical integration, variance reduction, convergence analysis, stochastic processes, and batch or parallel simulation.

### Optimisation

The optimisation module provides numerical optimisation methods, including gradient-based, derivative-free, constrained and stochastic approaches, together with diagnostics and convergence analysis.

### Public API

The package-level `montecarlo/__init__.py` exposes selected classes and functions from internal modules. This provides a consistent import interface without requiring users to know the internal package structure.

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

## Python and C++ Integration

The C++ backend is implemented as a native Python extension using pybind11.

| Component | Responsibility |
|---|---|
| `cpp/include/` | C++ header files and declarations |
| `cpp/src/` | C++ implementations |
| `cpp/bindings.cpp` | Python bindings for native functionality |
| `src/montecarlo/_cpp/` | Package namespace for the compiled extension |
| `src/montecarlo/_backend.py` | Backend selection and dispatch |

The extension module is named `_core` and is imported internally by the Python backend dispatcher.

### Backend Dispatch

The `_backend.py` module centralises backend selection through `dispatch()`.

Python functions provide the main implementation and, where a compatible native implementation exists, a C++ adapter. The dispatcher supports three backend options:

- **`auto`:** Uses a compatible C++ adapter when available; otherwise uses Python.
- **`python`:** Always executes the Python implementation.
- **`cpp`:** Requires a compatible native implementation and raises an error if one is unavailable.

Native adapters handle differences between Python and C++ interfaces. This allows the Python API to retain its expected argument conventions, return types and NumPy integration.

Operations involving Python callbacks remain on the Python implementation where no compatible native adapter exists. If a native implementation raises an exception after execution begins, the exception is propagated rather than silently falling back to Python.

### Native Extension Availability

The C++ extension is optional. The backend module attempts to import `_core` and records whether the extension loaded successfully. This allows the package to operate in Python-only environments without the compiled extension.

## Native Build Process

The C++ backend is built separately using CMake. The build configuration uses C++17, Python development components and pybind11 to create the extension. GoogleTest is used for the native C++ test suite when testing is enabled.

The `_core` extension is compiled from `bindings.cpp` and implementation files in `cpp/src/`, with headers included from `cpp/include/`.

### Building the Extension

From the repository root, configure the C++ build:

```bash
cmake -S cpp -B build/cpp \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
```

Build it:

```bash
cmake --build build/cpp --config Release
```

The Python environment used for configuration must have pybind11 installed. The CMake build is separate from the setuptools package build; installing the Python package does not by itself compile the C++ extension.

The compiled extension is made available in `src/montecarlo/_cpp/`. Locally built binary artefacts should not be committed to the repository.

### Running C++ Tests

The native C++ test suite uses GoogleTest and is integrated with CTest. After configuring and building with testing enabled, run:

```bash
ctest --test-dir build/cpp --output-on-failure
```

To configure without the C++ test target, add `-DBUILD_TESTING=OFF` to the CMake configure command.

## Testing Architecture

The project maintains separate Python and C++ test suites.

### Python Tests

The Python tests use pytest and cover simulation, optimisation, backend dispatch and integration behaviour. They validate the Python API, numerical behaviour, argument validation and backend selection.

### C++ Tests

The C++ tests use GoogleTest and cover the native implementation independently. They are built through CMake and executed through CTest.

The separate suites allow the Python interface and native implementations to be tested independently, while Python integration tests check that the two layers work together.

## Design Decisions

**Python remains the public interface.** Users interact with the same Python API regardless of whether a compatible operation executes in Python or C++. Application code does not need to interact directly with native bindings.

**The C++ backend is optional.** A Python-only installation remains functional. Native functionality provides an additional implementation rather than being a requirement for using the package.

**Backend selection is centralised.** Selection and dispatch are handled by `_backend.py`, avoiding duplicated selection logic across simulation modules.

**Native adapters preserve Python API behaviour.** Adapters handle differences in arguments, random-number generation and output formats.

**Unsupported native operations remain in Python.** The presence of a C++ extension does not imply that every operation has a native implementation. The dispatcher selects C++ only when a compatible adapter is available.

**Simulation and optimisation remain separate modules.** The package keeps simulation functionality distinct from numerical optimisation while exposing both through a unified Python interface.

## Current Limitations

The C++ backend supports selected simulation and statistical operations rather than the entire public API. Operations that depend on Python callbacks or lack compatible native adapters remain Python-based. The optimisation module currently uses the Python implementation.

The Python and C++ backends use different random-number generator implementations. Reproducibility is supported within each backend for a fixed seed or state, but identical random sequences across Python and C++ are not guaranteed.

Native support can be expanded while retaining the existing Python-facing interface.
