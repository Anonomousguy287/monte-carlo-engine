# C++ Headers

This directory contains the public C++ header files for the native backend of Monte Carlo Engine.

The headers declare the interfaces used by the C++ implementation, including simulation utilities, sampling operations, statistical calculations, random-number generation, and parallel execution.

## Organisation

- **Public declarations:** Classes, structures, functions, and interfaces exposed by the native backend.
- **Implementation:** Corresponding implementation code is maintained separately in `cpp/src/`.
- **Python bindings:** The native functionality is exposed to Python through the project's `pybind11` bindings.

## Design

- Keep public declarations and implementation details separate.
- Keep headers focused on clearly defined responsibilities.
- Document public interfaces and important behaviour.
- Avoid placing implementation details in headers unless required, such as templates or inline functions.

These headers form the interface between the C++ implementation and the rest of the native backend.