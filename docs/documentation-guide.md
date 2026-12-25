# Documentation Guide

## Overview

This directory contains the technical documentation for Monte Carlo Engine. The website is built using **MkDocs** with the Material for MkDocs theme. Python API reference pages are generated from source documentation using **mkdocstrings**. The C++ API reference is generated separately using Doxygen.

The documentation describes the library's functionality, architecture, mathematical foundations, backend implementation and practical usage.

## Documentation Structure

The main documentation pages are:

| File | Purpose |
|---|---|
| `index.md` | Documentation homepage and introduction to the library. |
| `usage.md` | Installation, basic usage, examples and backend selection. |
| `theory.md` | Mathematical foundations relevant to the implemented methods. |
| `architecture.md` | Package organisation, design decisions and Python/C++ integration. |
| `backend.md` | Backend selection, native operation coverage and limitations. |
| `cpp.md` | Generating and viewing the Doxygen C++ API reference. |
| `development.md` | Common development, testing and documentation commands. |

The `api/` pages provide the Python API reference and are generated from the package source and docstrings. The exact API page structure is maintained in the repository and MkDocs configuration.

The `notebooks/` directory is reserved for documentation accompanying interactive Jupyter notebook demonstrations. Add its README and notebooks when that material is ready.

## Building the Documentation

The documentation dependencies are managed through the project's development environment. From the repository root, synchronise the development dependencies:

```bash
uv sync --group dev
```

Start the local documentation server:

```bash
uv run mkdocs serve
```

Build the static site:

```bash
uv run mkdocs build
```

The generated website is placed in `site/`. Generated site files are build output and should not normally be committed to the source repository.

## Documentation Dependencies

The MkDocs site uses:

- **MkDocs** — documentation site generation.
- **Material for MkDocs** — website theme and navigation.
- **Mkdocstrings** — Python API reference generation.
- **PyMdown Extensions** — additional Markdown functionality.

Doxygen generates the C++ API reference separately. The generated reference can be copied into the MkDocs output when preparing the combined site; see [C++ API Documentation](cpp.md).

## Documentation Guidelines

- Describe behaviour that is present in the current implementation.
- Keep installation instructions, commands, imports and API names consistent with the repository.
- Use examples that can be run with the documented dependencies and supported interfaces.
- Distinguish Python functionality from operations that have native C++ support.
- State assumptions and limitations alongside mathematical explanations.
- Avoid presenting planned functionality as if it were already implemented.
- Prefer links to the relevant API reference or source documentation over duplicating long function descriptions.
- Regenerate and check the documentation after changing pages, navigation or source docstrings.
