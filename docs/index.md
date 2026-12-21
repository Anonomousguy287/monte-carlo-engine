# Monte Carlo Engine

A Python library for Monte Carlo simulation, statistical estimation, stochastic modelling and numerical optimisation, with an optional native C++ backend.

## Overview

Monte Carlo Engine is an independent software and engineering project exploring numerical simulation methods, statistical techniques and optimisation algorithms.

The library provides a consistent Python interface to its simulation and optimisation functionality, with selected native C++ implementations integrated through pybind11.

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

The library primarily uses Python and NumPy, with an optional C++ backend for selected operations.

Backend selection supports automatic selection, explicit Python execution and explicit C++ execution where a compatible native implementation is available.

## Documentation

Use the navigation to explore:

- **Usage:** Installation, examples and backend selection.
- **Theory:** Mathematical foundations and numerical methods.
- **Architecture:** Package organisation and Python/C++ integration.
- **API Reference:** Python modules, classes and functions.

## API Reference

The public Python interface is organised into two main components:

- **Simulation:** Sampling, probability distributions, statistical estimation, variance reduction, stochastic processes and parallel simulation.
- **Optimisation:** Gradient-based, derivative-free, constrained and stochastic optimisation methods.

The API reference uses mkdocstrings to document Python modules, classes, functions and their interfaces directly from the source code and docstrings.

Detailed module references are organised by functionality to make individual components easier to navigate.

For an introduction to using the library, see the [Usage Guide](usage.md).

## Project Scope

This is a Version 1.0 release of an independent engineering and software development project. It demonstrates numerical implementation, software architecture, testing and performance evaluation.

The library will continue to evolve as additional functionality and improvements are developed.