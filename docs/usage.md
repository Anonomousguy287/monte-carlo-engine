# Usage Guide

## 1. Overview

This guide provides an introduction to installing and using the Monte Carlo simulation and numerical optimisation library. It outlines the Python interface, basic usage examples, computational backend selection, and available project resources.

The library provides tools for Monte Carlo simulation, statistical estimation, variance reduction, stochastic processes, and numerical optimisation. Selected operations also support execution through an optional C++ backend.

This document serves as a starting point for using the library. More detailed explanations of individual functions, algorithms, and implementation details are provided through the relevant source documentation and examples.

## 2. Installation

### Requirements

- Python 3.10 or later
- NumPy
- SciPy
- Matplotlib

### Installing the package

Install the project in editable mode from its root directory:

```bash
pip install -e .
```

For development and testing dependencies:

```bash
pip install -e ".[dev]"
```

The C++ extension is built separately using CMake. Refer to the [Architecture Documentation](architecture.md) for details about the native build process.

## 3. Basic Usage

The library can be accessed through its Python API.

### Generating random samples

The sampling module provides functions for generating random observations from probability distributions.

```python
from montecarlo.simulation.sampling import uniform

samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000
)
```

This generates 100,000 samples from a uniform distribution over the interval [0, 1).

### Monte Carlo integration

The library also provides numerical integration through Monte Carlo estimation.

```python
from montecarlo.simulation.estimators import integrate

result = integrate(
    function=lambda x: x**2,
    lower=0.0,
    upper=1.0,
    samples=100_000,
    seed=42,
    confidence=0.95
)

print(result)
```

This example estimates the integral:

\[
\int_0^1 x^2\,dx = \frac{1}{3}
\]

The result is an estimate containing the statistical information provided by the library's `Estimate` type.

These examples demonstrate the basic workflow. Further functionality and more detailed demonstrations are available through the relevant modules, examples, and notebooks.

## 4. Computational Backend Selection

The library supports three backend selection modes through the `backend` parameter on compatible operations.

| Backend | Behaviour |
|---|---|
| `"auto"` | Selects the C++ implementation when a compatible native operation is available; otherwise uses Python. |
| `"python"` | Forces execution through the Python implementation. |
| `"cpp"` | Forces execution through a compatible C++ implementation. Raises an error if the extension or compatible operation is unavailable. |

### Automatic selection

The default option is `"auto"`. It allows the library to select an available implementation without requiring the user to manage backend selection manually.

```python
samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="auto"
)
```

### Explicit backend selection

Users can also select a particular implementation.

```python
# Use the Python implementation
samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="python"
)

# Use the C++ implementation
samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="cpp"
)
```

### Choosing a backend

- **Automatic selection:** Recommended for general use. It selects a compatible implementation where available.
- **Python:** Useful for debugging, comparing implementations, and operations that do not have native C++ support.
- **C++:** Useful for explicitly testing native functionality and comparing its behaviour with the Python implementation.

Not every operation currently has a native C++ implementation. Operations without a compatible native implementation remain on the Python backend when automatic selection is used.

The C++ extension must be built and available for native execution. Additionally, C++ execution is not guaranteed to be faster for every workload. Performance depends on the operation, workload size, and associated data conversion overhead.

For a detailed explanation of backend integration and native operation support, see [Backend Design](../src/montecarlo/BACKEND.md).

## 5. Examples and Applications

The `examples/` directory contains demonstrations of the library's functionality and practical applications.

Examples are organised into the following areas:

- **Simulation:** Basic Monte Carlo simulation and numerical integration.
- **Optimisation:** Demonstrations of numerical optimisation algorithms.
- **Applications:** Engineering and financial applications of Monte Carlo methods.

The `notebooks/` directory provides an environment for interactive demonstrations, experimentation, and visualisation.

These resources illustrate how the library's functionality can be applied to practical problems through its Python interface.

## 6. Testing

The project includes separate Python and C++ test suites.

### Python tests

Run the Python test suite using:

```bash
pytest
```

### C++ tests

After configuring and building the C++ project with CMake, run:

```bash
ctest --test-dir build/cpp --output-on-failure
```

Further information about the C++ build process and project structure is available in the [Architecture Documentation](architecture.md).

## 7. Further Documentation

The project documentation is organised into three main areas:

- **Architecture:** Project structure, design decisions, Python/C++ integration, and native build configuration.
- **Mathematical Theory:** Mathematical foundations, estimator derivations, variance reduction, stochastic processes, and optimisation methods.
- **Usage:** Installation, public API examples, backend selection, and available project resources.

For practical demonstrations, refer to the `examples/` and `notebooks/` directories.