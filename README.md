# Monte Carlo Engine

A Python-accessible Monte Carlo simulation and optimisation library with a C++ computational backend.

Monte Carlo Engine provides tools for random sampling, statistical estimation, stochastic simulation, variance reduction and numerical optimisation. It is designed around a Python interface, with selected computational routines implemented in C++ and exposed through [pybind11](https://pybind11.readthedocs.io/).

The project aims to provide a clear, reproducible and extensible foundation for Monte Carlo methods, with practical examples in engineering and finance.

## Features

### Monte Carlo simulation
- Random sampling from supported probability distributions.
- Reproducible simulations using random seeds.
- Statistical estimators, including means, variances and confidence intervals.
- One-dimensional and multidimensional random walks.
- Brownian motion and geometric Brownian motion.
- Convergence analysis and simulation diagnostics.

### Variance reduction
- Antithetic variates.
- Importance sampling and importance weights.
- Control variates.
- Common random numbers.

### Numerical optimisation
- Gradient-based optimisation methods.
- Stochastic gradient descent and Adam.
- Nelder–Mead optimisation.

### Computational backends
- Python backend for the public simulation interface.
- Optional C++ implementations for selected computational routines.
- Automatic backend selection with `backend="auto"`.
- Explicit backend selection with `backend="python"` or `backend="cpp"`.
- Python fallback when a compatible native implementation is unavailable in automatic mode.

The C++ backend is accessed through the existing Python API, so applications and examples do not need to call the native extension directly.

## Installation

Clone the repository and create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

Install the project in editable mode:

```bash
pip install -e ".[dev]"
```

The C++ extension requires a compatible C++ compiler, CMake and pybind11. Follow the C++ build instructions in the project documentation if you need to build or rebuild the native extension.

## Quick start

The public interface is Python-based. For example:

```python
from montecarlo.simulation.sampling import uniform_samples
from montecarlo.simulation.estimators import estimate_mean

samples = uniform_samples(
    100_000,
    lower=0.0,
    upper=1.0,
    seed=42,
)

result = estimate_mean(samples)

print(f"Estimated mean: {result}")
```

### Selecting a backend

Simulation functions that support native implementations accept a `backend` argument.

```python
# Automatically use C++ when a compatible implementation is available.
samples = uniform_samples(100_000, seed=42, backend="auto")

# Explicitly use the Python implementation.
samples = uniform_samples(100_000, seed=42, backend="python")

# Require the C++ implementation.
samples = uniform_samples(100_000, seed=42, backend="cpp")
```

The default is `backend="auto"`. If no compatible C++ implementation is available, automatic selection uses the Python implementation. Explicitly requesting an unavailable C++ implementation raises an error rather than silently falling back.

Not every operation has a native implementation. Some functionality, particularly operations involving arbitrary Python callbacks, remains Python-only.

See [Backend Architecture](src/montecarlo/BACKEND.md) for further details.

## Project structure

```text
monte-carlo-optimisation/
│
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
│
├── src/
│   └── montecarlo/
│       ├── __init__.py
│       ├── _backend.py
│       ├── BACKEND.md
│       │
│       ├── _cpp/
│       │   ├── __init__.py
│       │   └── README.md
│       │
│       ├── simulation/
│       │   ├── __init__.py
│       │   ├── core.py
│       │   ├── distributions.py
│       │   ├── sampling.py
│       │   ├── estimators.py
│       │   ├── random_walks.py
│       │   ├── convergence.py
│       │   ├── variance_reduction.py
│       │   └── parallel.py
│       │
│       └── optimisation/
│           ├── __init__.py
│           ├── base.py
│           ├── constrained.py
│           ├── derivative_free.py
│           ├── diagnostics.py
│           ├── gradient_based.py
│           └── stochastic.py
│
├── cpp/
│   ├── CMakeLists.txt
│   ├── bindings.cpp
│   ├── include/
│   │   └── montecarlo/
│   │       ├── *.hpp
│   │       └── README.md
│   └── src/
│       ├── *.cpp
│       └── README.md
│
├── tests/
│   ├── test_backend.py
│   ├── test_backend_integration.py
│   ├── simulation/
│   ├── optimisation/
│   └── cpp/
│
├── examples/
│   ├── README.md
│   ├── try_cpp.py
│   ├── simulation/
│   ├── optimisation/
│   └── applications/
│       ├── common.py
│       ├── engineering/
│       └── finance/
│
├── benchmarks/
│   ├── results/
│   │   └── backend_benchmarks.csv
│   └── simulation/
│       ├── README.md
│       └── benchmark_backends.py
│
├── docs/
│   ├── architecture/
│   │   └── README.md
│   ├── theory/
│   │   └── README.md
│   └── usage/
│       └── README.md
│
└── notebooks/
    └── README.md
```

- `src/montecarlo/`: Python public API and simulation orchestration.
- `cpp/`: C++ implementations, headers, bindings and native tests.
- `tests/`: Python correctness and backend integration tests.
- `examples/`: runnable examples covering simulation, optimisation, engineering and finance.
- `benchmarks/`: performance measurement scripts and results.
- `docs/`: project documentation, mathematical notes and design decisions.

## Testing

Run the Python test suite:

```bash
pytest
```

Build and test the C++ components using CMake:

```bash
cmake -S cpp -B build/cpp
cmake --build build/cpp
ctest --test-dir build/cpp --output-on-failure
```

The project uses automated tests to check numerical behaviour, input validation, reproducibility and consistency between supported Python and C++ implementations.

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

The benchmarks measure the public API, including Python-to-C++ binding and data-conversion overhead. Initial measurements show that the Python/NumPy implementations are faster for the workloads tested so far. The native backend is therefore not currently presented as a universal performance improvement.

See the [simulation benchmark documentation](benchmarks/simulation/README.md) for methodology and results.

## Examples

Runnable examples are provided in the `examples/` directory.

They demonstrate simulation workflows, optimisation methods and practical applications in engineering and finance.

## Current limitations

- Native C++ support is available for selected operations, not the entire library.
- Operations requiring arbitrary Python callbacks remain Python-based.
- Python and C++ random-number generators may produce different sequences even when given the same seed.
- Performance depends on workload size, implementation details, data conversion and hardware.
- The library is still developing its broader numerical validation and documentation.

## Future development

Potential areas for further development include:

- Expanding native C++ support where benchmarking demonstrates a meaningful benefit.
- Improving performance for larger simulation workloads.
- Extending statistical diagnostics and convergence analysis.
- Adding further optimisation algorithms and simulation methods.
- Expanding engineering and financial applications.
- Developing interactive Jupyter notebooks and educational demonstrations.
- Improving documentation and benchmark coverage.

## Project philosophy

The project prioritises correctness, reproducibility, clear interfaces and maintainable implementations.

New functionality should be supported by appropriate tests and, where useful, runnable examples or benchmarks. Native implementations should complement the Python API rather than introduce unnecessary duplication or complexity.

## Licence

See the repository licence for terms of use.