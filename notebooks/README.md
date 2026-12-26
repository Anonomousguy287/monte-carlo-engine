# Monte Carlo Engine Notebooks

This directory contains executable Jupyter notebooks that explain and demonstrate the
simulation, estimation, random-process, optimisation and backend functionality of
Monte Carlo Engine.

## Contents

- `backend/`: Python and native C++ backend selection.
- `simulation/`: simulation configuration, sampling, distributions, estimation,
  convergence, variance reduction, random walks and parallel execution.
- `optimisation/`: optimisation foundations, gradient-based, derivative-free,
  constrained and stochastic methods, plus diagnostics.

## Requirements

From the repository root, install the project and development dependencies:

```bash
uv sync --extra dev --group dev
```

Launch JupyterLab:

```bash
uv run jupyter lab
```

Open a notebook and select the project's `.venv` Python kernel. The notebooks use
Python; Julia is not required.

## Running notebooks

The notebooks are designed to run within the project's Python environment.

From the repository root, install the development dependencies:

```bash
uv sync --extra dev --group dev
```

Launch JupyterLab:

```bash
uv run jupyter lab
```

Open the `notebooks/` directory and select the notebook you want to run.

Run cells from top to bottom unless a notebook explicitly says otherwise. Some
examples use random sampling, so numerical outputs can vary unless a seed is fixed.

The notebooks distinguish exact mathematical identities from Monte Carlo estimates
and numerical approximations.

For reliable comparisons, record the seed, sample size, backend, parameter values and
relevant software versions. Do not interpret a single random run as proof of a general
statistical property.

## Mathematical rendering

Equations are written in LaTeX in Markdown cells. JupyterLab renders them using
MathJax. Use `$...$` for inline mathematics and `$$...$$` for displayed equations.
On GitHub, notebooks can be previewed in the browser; run them locally for interactive
execution.

## Relationship to the library

Examples are intended to use the public Python interface wherever possible. The
notebooks are educational demonstrations, not a replacement for the API reference or
the automated test suite. If an example appears inconsistent with the installed
version, check the current implementation and API documentation.
