# Monte Carlo Engine

## Overview

The `montecarlo` package provides tools for Monte Carlo simulation, statistical estimation, stochastic modelling and numerical optimisation.

The library is organised around two main areas:

- **Simulation:** Provides random sampling, probability distributions, statistical estimation, stochastic processes, variance reduction and simulation utilities.
- **Optimisation:** Provides gradient-based, derivative-free, constrained and stochastic optimisation methods, together with convergence analysis and diagnostic tools.

The package is primarily implemented in Python, with an optional native C++ backend for selected computational operations. The Python interface provides a consistent entry point to both implementations.

## Package Structure

The package is organised into the following main components:

```text
montecarlo/
├── __init__.py
├── _backend.py
├── _cpp/
├── BACKEND.md
├── simulation/
└── optimisation/
```

### Core Components

| Component | Purpose |
|---|---|
| `__init__.py` | Defines the package-level public interface and exports supported functionality. |
| `_backend.py` | Manages backend validation, selection and dispatch between Python and native implementations. |
| `_cpp/` | Contains the optional compiled C++ extension and its Python integration. |
| `simulation/` | Contains Monte Carlo simulation, sampling, statistical estimation and stochastic modelling functionality. |
| `optimisation/` | Contains numerical optimisation algorithms, constraints, stochastic methods and diagnostics. |
| `BACKEND.md` | Documents the Python/C++ backend architecture and supported native operations. |

## Simulation

The simulation component provides functionality for generating random samples, estimating statistical quantities and modelling stochastic systems.

Its main areas include:

### Random Sampling and Probability Distributions

- Continuous and discrete probability distributions.
- Uniform, normal and exponential sampling.
- Inverse transform and rejection sampling.
- Multivariate sampling.
- Metropolis–Hastings and Gibbs sampling.
- Reproducible random-number generation through configurable seeds.

### Statistical Estimation

- Sample means, variances and probabilities.
- Standard errors and confidence intervals.
- Monte Carlo numerical integration.
- Sequential estimation.
- Statistical summaries and estimation utilities.

### Variance Reduction

- Antithetic variates.
- Importance sampling.
- Control variates.

These methods provide ways to improve the efficiency and precision of Monte Carlo estimators.

### Stochastic Processes and Random Walks

- Discrete random walks.
- Brownian motion.
- Geometric Brownian motion.
- Euler–Maruyama numerical integration.
- Diffusion processes.
- Particle transport.

### Convergence and Simulation Analysis

- Running means and variances.
- Confidence interval evolution.
- Simulation convergence analysis.
- Repeatability checks.
- Gelman–Rubin convergence diagnostics.
- Error analysis against sample size.

### Parallel Simulation

- Independent random-number generator streams.
- Batch simulation utilities.
- Parallel statistical estimation.

## Numerical Optimisation

The optimisation component provides algorithms for solving numerical optimisation problems across deterministic and stochastic settings.

Its functionality is organised into several areas.

### Gradient-Based Optimisation

Includes methods such as:

- Gradient Descent.
- Stochastic Gradient Descent.
- Mini-batch Gradient Descent.
- Momentum and Nesterov acceleration.
- Adagrad and RMSProp.
- Adam and AdamW.
- BFGS and L-BFGS.
- Conjugate Gradient.
- Newton's Method.
- Coordinate Descent.

### Derivative-Free Optimisation

Includes methods that do not require analytical gradients:

- Nelder–Mead.
- Powell's Method.
- Pattern Search.
- Hooke–Jeeves.
- Random Search and Grid Search.
- Simulated Annealing.
- Differential Evolution.
- Particle Swarm Optimisation.
- Genetic Algorithms.
- CMA-ES.
- Bayesian Optimisation.

### Constrained Optimisation

Provides methods and tools for optimisation problems involving equality and inequality constraints, including:

- Penalty and Barrier Methods.
- Interior Point Methods.
- Augmented Lagrangian Methods.
- Projected Gradient Descent.
- Active Set Methods.
- Lagrange Multipliers and KKT Conditions.
- Sequential Quadratic Programming.
- Linear and Quadratic Programming.

### Stochastic Optimisation

Includes methods for optimisation problems involving randomness, noisy objective functions and simulation-based evaluation.

Examples include:

- Stochastic Approximation.
- Simultaneous Perturbation Stochastic Approximation (SPSA).
- Sample Average Approximation.
- Variance-Reduced Gradient Methods.
- Noisy Evolutionary Optimisation.
- Ranking and Selection.
- Response Surface Methodology.
- Optimisation Under Uncertainty.

### Diagnostics and Analysis

The optimisation component also provides tools for:

- Gradient and numerical stability checks.
- Convergence analysis.
- Constraint violation analysis.
- Function evaluation counting.
- Initial-condition and hyperparameter analysis.
- Comparing optimisation methods.
- Comparing selected results against SciPy.

## Python and C++ Integration

The Python interface is the primary way to use the library.

An optional C++ extension, integrated through pybind11, provides native implementations for selected simulation and statistical operations.

Backend selection is controlled through the `backend` argument where supported:

| Backend | Behaviour |
|---|---|
| `auto` | Uses a compatible native implementation when available, otherwise Python. |
| `python` | Forces the Python implementation. |
| `cpp` | Requires a compatible native implementation. |

Native support is currently focused on selected simulation operations. The optimisation component and operations requiring unsupported Python callbacks remain Python-side.

The C++ backend is optional, and the library remains usable without a compiled extension.

For further details, see [`BACKEND.md`](BACKEND.md).

## Limitations and Scope

The library provides a collection of simulation and optimisation methods, but not every operation has a native C++ implementation.

Current limitations include:

- **Partial native coverage:** The C++ backend supports selected simulation and statistical operations. Optimisation remains implemented in Python.
- **Different random-number generators:** Python and C++ backends do not produce identical random sequences, even when given the same seed.
- **Performance variability:** Native execution is not guaranteed to outperform NumPy-based Python implementations.
- **Numerical considerations:** Simulation and optimisation results depend on algorithm assumptions, numerical precision, input conditions and convergence behaviour.
- **Application scope:** Included examples demonstrate individual techniques and are not intended to replace specialised production-grade financial or engineering software.

These limitations reflect the current scope of the library and may change as additional functionality is developed.

## Basic Usage

The package exposes its supported functionality through the `montecarlo` Python interface.

For example, generating random samples and calculating a statistical estimate:

```python
from montecarlo import uniform, estimate_mean

samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="auto",
)

result = estimate_mean(samples)

print(result)
```

The optimisation functionality can also be accessed through the package interface:

```python
from montecarlo import (
    ObjectiveFunction,
    OptimisationConfig,
    GradientDescent,
)
```

Individual algorithms and their configuration requirements are documented in their respective modules and the API reference.

## Design Approach

The library follows several design principles:

- **Consistent Python interface:** Users interact with the library through Python without needing to manage native implementation details.
- **Modular organisation:** Simulation and optimisation functionality are separated into dedicated components.
- **Optional native acceleration:** Selected operations can use C++ implementations without making the native extension a mandatory dependency.
- **Explicit backend behaviour:** Backend selection is centralised and unsupported native operations do not silently execute through a different backend when explicitly requested.
- **Numerical validation:** Input validation and output checks are used throughout supported operations.
- **Extensibility:** New algorithms and native implementations can be introduced without requiring applications to change their overall interface.

## Further Documentation

- [`BACKEND.md`](BACKEND.md) — Python/C++ integration and backend selection.
- [`../../README.md`](../../README.md) — Project overview, installation and quick start.
- [`../../docs/architecture.md`](../../docs/architecture.md) — Internal architecture and design.
- [`../../docs/theory.md`](../../docs/theory.md) — Mathematical and numerical background.
- [`../../docs/usage.md`](../../docs/usage.md) — Usage instructions and examples.

