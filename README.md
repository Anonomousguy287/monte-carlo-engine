# Monte Carlo Engine

A Python-accessible Monte Carlo simulation and numerical optimisation library with an optional C++ computational backend.

Monte Carlo Engine provides tools for random sampling, statistical estimation, stochastic simulation, variance reduction and numerical optimisation. It is built around a Python interface, with selected computational routines implemented in C++ and exposed through [pybind11](https://pybind11.readthedocs.io/).

The project aims to provide a clear, reproducible and extensible foundation for exploring Monte Carlo methods, with practical examples in engineering and finance.

**Version 1.0** brings together the project's current simulation, optimisation and computational functionality. It is an independent engineering and software development project demonstrating numerical methods, software architecture, testing and computational implementation.

## Features

### Monte Carlo simulation

- Random sampling from supported continuous and discrete probability distributions.
- Reproducible simulations through configurable random seeds.
- Statistical estimation, including sample means, variances, standard errors and confidence intervals.
- Monte Carlo numerical integration.
- One-dimensional and multidimensional random walks.
- Brownian motion and geometric Brownian motion simulation.
- Convergence analysis and simulation diagnostics.
- Parallel simulation utilities for supported workloads.

### Variance reduction

- Antithetic variates for reducing estimator variance through negatively correlated samples.
- Importance sampling and importance weighting for sampling from alternative probability distributions.
- Control variates for improving estimation efficiency using correlated auxiliary variables.
- Common random numbers for reducing variance when comparing simulated systems.

### Numerical optimisation

- Gradient-based optimisation methods.
- Stochastic gradient descent and Adam.
- Derivative-free optimisation, including Nelder–Mead.
- Constrained optimisation methods.
- Optimisation diagnostics and convergence monitoring.

### Computational backends

- Python interface providing a consistent entry point to the library.
- Optional C++ implementations for selected computational routines.
- Automatic backend selection with `backend="auto"`.
- Explicit backend selection with `backend="python"` or `backend="cpp"`.
- Python fallback when a compatible native implementation is unavailable in automatic mode.
- Native integration through pybind11 without requiring applications to interact directly with the C++ extension.

The C++ backend is accessed through the existing Python API. Applications and examples do not need to call the native extension directly.

## Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Anonomousguy287/monte-carlo-engine.git
cd monte-carlo-engine

python -m venv .venv
```

Activate the environment:

```bash
# Linux and macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the project and its development dependencies:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Building the C++ extension

The optional native extension requires a compatible C++ compiler, CMake and pybind11.

From the repository root, configure and build it with:

```bash
cmake -S cpp -B build/cpp \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build/cpp --parallel
```

The Python implementation remains available without the compiled extension.

## Quick Start

The public interface is Python-based. For example:

```python
from montecarlo.simulation.sampling import uniform
from montecarlo.simulation.estimators import integrate

samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="auto",
)

result = integrate(
    function=lambda x: x**2,
    lower=0.0,
    upper=1.0,
    samples=100_000,
    seed=42,
)

print(f"Estimated integral: {result}")
```

### Selecting a backend

Operations with compatible native implementations accept a `backend` argument.

```python
# Automatically select an available implementation.
samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="auto",
)

# Explicitly use Python.
samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="python",
)

# Require the C++ implementation.
samples = uniform(
    low=0.0,
    high=1.0,
    size=100_000,
    backend="cpp",
)
```

The default is `backend="auto"`. If no compatible C++ implementation is available, automatic selection uses the Python implementation. Explicitly requesting an unavailable C++ implementation raises an error rather than silently falling back.

Not every operation has a native implementation. Some functionality, particularly operations involving arbitrary Python callbacks, remains Python-only.

See [Backend Architecture](src/montecarlo/BACKEND.md) for further details.

## Project Structure

```text
monte-carlo-engine/
├── cpp/              # C++ backend and native implementations
├── docs/             # Project documentation and API references
│   └── notebooks/    # Mathematical and computational notebooks
├── examples/         # Simulation, optimisation and application examples
├── benchmarks/       # Performance benchmarks and results
├── src/              # Python package
│   └── montecarlo/
├── tests/            # Python and C++ test suites
├── .github/          # CI workflows
├── Doxyfile          # Doxygen configuration
├── mkdocs.yml        # MkDocs configuration
├── pyproject.toml    # Python project configuration
├── uv.lock           # Dependency lockfile
├── LICENSE
└── README.md
```

Main directories:

- `src/montecarlo/`: Python public API, simulation and optimisation functionality.
- `cpp/`: C++ implementations, headers, bindings and native tests.
- `tests/`: Python correctness and backend integration tests, alongside the C++ test suite.
- `examples/`: Runnable examples covering simulation, optimisation, engineering and finance.
- `benchmarks/`: Performance measurement scripts and results.
- `docs/`: Project documentation, mathematical notes and design decisions.
- `docs/notebooks/`: Documentation relating to the project's notebook demonstrations.

## Testing

Run the Python test suite:

```bash
python -m pytest
```

Build and run the C++ test suite:

```bash
cmake -S cpp -B build/cpp \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build/cpp --parallel
ctest --test-dir build/cpp --output-on-failure
```

The test suites check numerical behaviour, input validation, reproducibility and consistency between supported Python and C++ implementations.

See the [Testing Documentation](https://anonomousguy287.github.io/monte-carlo-engine/testing/) for further information.

## Benchmarks

The project includes a Python-versus-C++ backend benchmark covering selected sampling and estimation operations.

Run it from the repository root:

```bash
python benchmarks/simulation/benchmark_backends.py
```

Results are written to:

```text
benchmarks/results/backend_benchmarks.csv
```

The benchmarks measure the public API, including Python-to-C++ binding and data-conversion overhead. Initial measurements show that the Python/NumPy implementations are faster for the workloads tested so far. The native backend is therefore not presented as a universal performance improvement.

Performance depends on workload size, implementation details, data conversion and hardware. Optimisation decisions should be guided by measured results rather than assumed speed advantages.

See the [simulation benchmark documentation](benchmarks/simulation/README.md) for methodology and results.

## Comparison with Established Scientific Libraries

Monte Carlo Engine is an independent, focused project rather than a replacement for established scientific computing libraries.

Libraries such as [SciPy](https://scipy.org/) provide a much broader range of numerical algorithms, extensive testing and a mature scientific Python ecosystem. For general-purpose scientific computing and production applications, SciPy and other established libraries will often be the more appropriate choice.

This project instead focuses on bringing together selected Monte Carlo simulation, variance reduction, stochastic process and optimisation methods behind a consistent Python interface, with an optional C++ backend. It also serves as an engineering project demonstrating numerical implementation, testing, documentation and Python/C++ integration.

## Examples

Runnable examples are provided in the `examples/` directory.

They demonstrate simulation workflows, optimisation methods and practical applications in engineering and finance.

See the [Examples README](examples/README.md) for an overview and instructions.

## Documentation

The documentation covers the library's design, mathematical foundations, usage and implementation details.

- **[Project Documentation](https://anonomousguy287.github.io/monte-carlo-engine/):** Main documentation site, including guides and API references.
- **[C++ API Reference](https://anonomousguy287.github.io/monte-carlo-engine/cpp-api/):** Detailed C++ symbol documentation generated using Doxygen.
- **[Architecture](docs/architecture.md):** Project structure, design decisions, backend integration and C++ build process.
- **[Mathematical Theory](docs/theory.md):** Mathematical foundations behind the implemented methods.
- **[Usage Guide](docs/usage.md):** Installation, basic usage, backend selection and examples.
- **[Backend Architecture](src/montecarlo/BACKEND.md):** Python/C++ integration and native backend support.

## Current Limitations

- Native C++ support is available for selected operations, not the entire library.
- Operations requiring arbitrary Python callbacks remain Python-based.
- Python and C++ random-number generators may produce different sequences even when given the same seed.
- Performance depends on workload size, implementation details, data conversion and hardware.
- The application examples are introductory demonstrations rather than production-level financial or engineering models.
- The project has a smaller scope, user base and development history than established scientific computing libraries.

## Project Philosophy

The project prioritises correctness, reproducibility, clear interfaces and maintainable implementations.

New functionality should be supported by appropriate tests and, where useful, runnable examples or benchmarks. Native implementations should complement the Python API rather than introduce unnecessary duplication or complexity.

## Licence

See the repository licence for terms of use.

## Acknowledgements

AI tools were used to assist with drafting and refining parts of the project's documentation and jupyter notebooks. Technical content, implementation decisions and project development remain the responsibility of the author.
