# Documentation

## Overview

This directory contains the technical documentation for Monte Carlo Engine.

The documentation is built using **MkDocs** with the Material for MkDocs theme. It provides an organised reference for the library's functionality, architecture, mathematical foundations, backend implementation and practical usage.

The documentation is intended to help users understand the library, explore its functionality and learn how to apply its simulation and optimisation methods.

## Documentation Structure

The documentation is organised into the following areas:

```text
docs/
├── index.md
├── usage.md
├── theory.md
├── architecture.md
├── backend.md
├── notebooks/
│   └── README.md
└── api/
    └── ...
```

### Main Documentation

| File | Purpose |
|---|---|
| `index.md` | Main documentation homepage and introduction to the library. |
| `usage.md` | Installation instructions, basic usage and examples. |
| `theory.md` | Mathematical and statistical foundations behind the implemented methods. |
| `architecture.md` | Internal package organisation and software architecture. |
| `backend.md` | Python and C++ backend integration, selection and execution. |

### API Reference

The `api/` directory contains reference documentation for the public Python interface.

It is organised by functionality, covering the simulation and optimisation components.

API pages use Mkdocstrings to generate reference documentation from the Python source code and its docstrings.

### Notebooks

The `notebooks/` directory contains documentation and practical Jupyter notebook demonstrations.

These notebooks are intended to provide interactive examples of simulation, statistical estimation, stochastic modelling, variance reduction and numerical optimisation.

## Building the Documentation

MkDocs and its documentation dependencies are managed through the project's development environment.

To install the project development dependencies:

```bash
uv sync --dev
```

To start the local documentation server:

```bash
uv run mkdocs serve
```

The documentation can then be viewed in a web browser using the local address displayed by MkDocs.

To build the documentation:

```bash
uv run mkdocs build
```

The generated website is placed in the `site/` directory.

The generated files are build output and should not normally be committed to the source repository.

## Documentation Dependencies

The documentation uses:

- **MkDocs** — documentation site generation.
- **Material for MkDocs** — website theme and navigation.
- **Mkdocstrings** — Python API reference generation.
- **PyMdown Extensions** — additional Markdown functionality.

Doxygen is used separately to generate reference documentation from the C++ source comments. Its generated documentation can be linked from the main MkDocs website.

## Documentation Guidelines

Documentation should reflect the current implementation of the library.

Examples and API references should use existing public functionality and accurately describe supported behaviour.

Mathematical explanations should clearly identify relevant assumptions