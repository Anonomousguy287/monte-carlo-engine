# Usage Guide

## Overview

This guide introduces installation and basic use of Monte Carlo Engine. It outlines the Python interface, example workflows, backend selection and other project resources.

The library provides tools for Monte Carlo simulation, statistical estimation, variance reduction, stochastic processes and numerical optimisation. Selected operations also support execution through an optional C++ backend.

This guide is an entry point. Detailed function interfaces are documented in the Python API reference, while mathematical and implementation details are covered in the theory and architecture documentation.

## Installation

### Requirements

The project requires Python 3.10 or later. Runtime dependencies are declared in `pyproject.toml`; the package uses NumPy and SciPy, with Matplotlib used by plotting functionality and examples where applicable.

### Install the package

From the repository root, install the package in editable mode:

```bash
pip install -e .
```

For development dependencies managed by the project, use:

```bash
uv sync --group dev
```

The C++ extension is built separately using CMake. See the [Architecture Documentation](architecture.md) and [C++ backend README](https://github.com/Anonomousguy287/monte-carlo-engine/blob/feature/documentation/cpp/README.md) for native build instructions. Installing the Python package does not by itself build the native extension.

## Basic Usage

The library is accessed through its Python API.

### Generating Random Samples

The sampling module provides functions for generating random observations from probability distributions.

```python
from montecarlo.simulation.sampling import uniform

samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
)
```

This generates 100,000 samples from a uniform distribution over the interval [0, 1).

### Monte Carlo Integration

The library provides numerical integration through Monte Carlo estimation.

```python
from montecarlo.simulation.estimators import integrate

result = integrate(
    function=lambda x: x**2,
    lower=0.0,
    upper=1.0,
    samples=100_000,
    seed=42,
    confidence=0.95,
)

print(result)
```

The exact integral in this example is:

\[
\int_0^1 x^2\,dx = \frac{1}{3}
\]

The returned result contains the estimate and statistical information provided by the library's `Estimate` type.

## Computational Backend Selection

Compatible operations support three backend modes through the `backend` parameter.

| Backend | Behaviour |
|---|---|
| `"auto"` | Selects a compatible C++ implementation when available; otherwise uses Python. |
| `"python"` | Forces execution through the Python implementation. |
| `"cpp"` | Requires a compatible C++ implementation and raises an error if the extension or operation is unavailable. |

### Automatic Selection

The default option is `"auto"`:

```python
samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="auto",
)
```

### Explicit Backend Selection

```python
python_samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="python",
)

cpp_samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="cpp",
)
```

Only functions that explicitly support backend selection accept this argument. With `"auto"`, operations without a compatible native adapter use Python. An explicit `"cpp"` request for an unsupported operation raises an error.

Automatic selection is recommended for general use. Python selection is useful for debugging and comparison, while explicit C++ selection is useful when testing native support. C++ execution is not guaranteed to be faster; performance depends on the operation, workload size and data-conversion overhead.

For implementation details, see [Backend Design](backend.md).

## Examples and Applications

The `examples/` directory contains demonstrations organised around simulation, optimisation and application problems. The examples include financial and engineering applications.

Jupyter notebooks are intended to provide interactive mathematical demonstrations, numerical experiments and visualisations. Consult the notebooks README when those materials are available.

## Testing

The project has separate Python and C++ test suites.

Run the Python tests from the repository root:

```bash
uv run pytest
```

After configuring and building the C++ project with CMake, run the native tests:

```bash
ctest --test-dir build/cpp --output-on-failure
```

See the [Testing Documentation](testing/index.md) for further information.

## Further Documentation

- **Architecture:** Package structure, design decisions, Python/C++ integration and native build configuration.
- **Mathematical theory:** Foundations and numerical methods relevant to the implemented functionality.
- **Backend:** Backend selection, native adapters and limitations.
- **API reference:** Detailed Python interfaces.
- **C++ reference:** Native C++ declarations and implementation documentation.

For practical demonstrations, see the `examples/` directory and, when available, the `notebooks/` directory.
