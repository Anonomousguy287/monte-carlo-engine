# C++ Backend

## Overview

The C++ backend provides native implementations of selected computationally intensive operations within Monte Carlo Engine.

It is designed to work alongside the Python implementation, allowing supported operations to be executed using native C++ code through **pybind11**.

The C++ backend is optional. The library can operate using its Python implementation without requiring the native extension to be installed.

## Project Structure

The C++ implementation is organised into two main directories:

- `include/` — C++ header files containing declarations, interfaces and public definitions.
- `src/` — C++ source files containing the corresponding implementations.

Header files describe the functionality exposed by the C++ components, while source files contain their implementation details.

## Python Integration

The native backend is connected to Python using pybind11.

The Python backend management system determines which implementation is used for supported operations.

Three backend modes are available:

| Backend | Behaviour |
|---|---|
| `auto` | Uses the native implementation when a compatible implementation is available; otherwise uses Python. |
| `python` | Forces execution through the Python implementation. |
| `cpp` | Requires a compatible native implementation and raises an error if one is unavailable. |

Not every operation has a native implementation. Operations without a compatible C++ implementation continue to use Python where supported.

## Random Number Generation

The Python and C++ implementations use different random-number generation mechanisms.

Consequently, using the same seed does not guarantee identical random sequences or identical simulation outputs across the two backends.

Each backend provides reproducible results within its own implementation when the same conditions and seed are used.

## Building the C++ Backend

The native extension is built separately using CMake.

A C++ compiler, CMake and pybind11 are required to build the extension.

From the project root, configure the C++ build:

```bash
cmake -S cpp -B build/cpp
```

Build the project:

```bash
cmake --build build/cpp --config Release
```

The native extension must be built and available to the Python package for the C++ backend to be used.

To build without the C++ test suite:

```bash
cmake -S cpp -B build/cpp -DBUILD_TESTING=OFF
```

## Testing

The C++ test suite checks the native implementation independently.

Run the tests using:

```bash
ctest --test-dir build/cpp --output-on-failure
```

The Python test suite should also be run to check the integration between the Python package and the optional native extension.

## Performance Considerations

The native backend is not guaranteed to outperform the Python implementation.

Python operations may use highly optimised NumPy routines, while native execution can introduce additional overhead through Python-to-C++ bindings and data conversion.

Performance depends on the operation, workload size and implementation.

The benchmark results should therefore be used to evaluate performance rather than assuming that native execution is always faster.

## Documentation

C++ header files contain Doxygen-style documentation comments, including file descriptions, brief summaries and explanations of important declarations.

The main project documentation is maintained using MkDocs. The backend architecture and Python integration are described separately in the project documentation.

## Design Scope

The C++ backend is intended to complement the Python implementation rather than replace it.

The Python implementation remains the primary interface, while C++ provides native support for selected simulation and statistical operations.

Optimisation functionality remains implemented in Python.