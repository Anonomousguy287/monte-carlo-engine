# C++ Public Headers

This directory contains the public C++ header files for the native backend of Monte Carlo Engine.

The `.hpp` files declare the interfaces used by the native C++ components, including simulation utilities, sampling operations, statistical calculations, random-number generation and parallel execution.

## Organisation

The header files are organised by component and correspond to the implementation files maintained in `cpp/src/`.

Each header provides declarations for its associated functionality, while the corresponding `.cpp` file contains the implementation.

This separation keeps the public interfaces distinct from their implementation details.

## Python Integration

Selected functionality declared in these headers is exposed to Python through the project's **pybind11** bindings.

The headers define the C++ interfaces, while the binding layer determines which components and operations are accessible through the Python package.

Not every C++ interface necessarily has a direct Python equivalent.

## Design Principles

- Keep public declarations separate from implementation details.
- Keep headers focused on clearly defined responsibilities.
- Document public interfaces and important behaviour.
- Avoid placing implementation details in headers unless required, such as for templates or inline functions.
- Maintain consistent interfaces across related components.

## API Documentation

Detailed documentation for C++ classes, functions and declarations is generated from the headers and source files using Doxygen.

See the [C++ API reference](../../../docs/cpp-reference/index.md) for the backend overview and generated API documentation.

For build instructions and the wider native backend architecture, see the [C++ backend README](../../README.md).