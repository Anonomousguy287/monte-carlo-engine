# Python API reference

The public Python API is exposed through `montecarlo` and its `simulation` and `optimisation` subpackages. The reference below is generated from the installed source package by `mkdocstrings`.

For task-oriented explanations, start with the [Simulation](../simulation/index.md) and [Optimisation](../optimisation/index.md) guides. This API reference is intended for exact signatures, parameters, return values and source docstrings.

## Top-level package

::: montecarlo
    options:
      members:
        - __version__
      show_root_heading: true
      show_source: false

## Simulation package

::: montecarlo.simulation
    options:
      show_root_heading: true
      show_source: false

## Optimisation package

::: montecarlo.optimisation
    options:
      show_root_heading: true
      show_source: false

## Backend utilities

See [Backend selection and dispatch](backend.md) for the backend modes and helper API.
