# Monte Carlo Engine

Monte Carlo Engine is a Python library for Monte Carlo simulation, statistical estimation, stochastic modelling and numerical optimisation, with an optional native C++ backend for selected operations.

## Overview

The library provides a Python-facing interface to its simulation and optimisation functionality. Selected computational operations can use native C++ implementations exposed through pybind11. The native extension is optional; the Python implementation remains available without it.

## Main Components

### Monte Carlo Simulation

- Random sampling and probability distributions.
- Statistical estimation and numerical integration.
- Variance reduction techniques.
- Stochastic processes and random walks.
- Convergence analysis and parallel simulation utilities.

### Numerical Optimisation

- Gradient-based optimisation.
- Derivative-free optimisation.
- Constrained optimisation.
- Stochastic optimisation.
- Numerical diagnostics and convergence analysis.

### Computational Backends

Python and NumPy provide the primary implementation. Compatible operations may also be executed using the optional C++ backend. Backend selection supports automatic selection, explicit Python execution and explicit C++ execution where a compatible native implementation is available.

## Documentation

Use the navigation to explore the usage guide, mathematical foundations, project architecture, backend design and API references.

- **Usage:** Installation, basic examples and backend selection.
- **Theory:** Mathematical foundations and numerical methods relevant to the library.
- **Architecture:** Package organisation, design decisions and Python/C++ integration.
- **Backend:** Details of backend selection and native operation coverage.
- **API reference:** Python modules, classes and functions documented from the source code.
- **C++ reference:** Native C++ interfaces generated from the documented headers and source files.

For an introduction to using the library, see the [Usage Guide](usage.md).

## Project Scope

Monte Carlo Engine is an independent software and engineering project. Its scope is the implementation and demonstration of numerical simulation, statistical and optimisation methods through a consistent Python interface, with selected native C++ support.

Documentation and examples should describe the functionality present in the current release. The API reference is generated from source code and docstrings; the C++ reference is generated separately using Doxygen.
