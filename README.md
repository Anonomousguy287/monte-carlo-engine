# Monte Carlo Engine

A Python-accessible Monte Carlo simulation and optimisation library with a C++ computational backend.

## Project status

Early development. The initial implementation focuses on a small, testable foundation before adding
variance-reduction methods, optimisation algorithms, applications, and C++ acceleration.

## Architecture

- `src/montecarlo/`: Python API and orchestration.
- `cpp/`: C++ kernels exposed to Python with pybind11.
- `tests/`: correctness tests.
- `benchmarks/`: performance comparisons.
- `examples/`: runnable usage examples.
- `docs/`: mathematical notes and design decisions.

## Development setup

Create and activate a virtual environment, then install the package in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

The first milestone is a correct Python implementation. The C++ extension will be added and benchmarked
as a separate implementation of selected compute-heavy kernels; it should not silently replace the
reference Python implementation.

## Planned milestones

1. Basic estimators, reproducible sampling, result statistics, and tests.
2. Box–Muller and selected distributions.
3. Antithetic variates, importance sampling, and control variates.
4. C++ kernel + Python bindings + correctness/performance comparisons.
5. GD, SGD, Adam, and Nelder–Mead.
6. Finance/engineering examples, convergence analysis, and documentation.

Only mark a feature complete once it has tests and an example or benchmark where appropriate.
