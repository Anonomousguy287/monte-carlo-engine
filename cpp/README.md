# C++ Backend

## Overview

The C++ backend provides native implementations of selected computational operations within Monte Carlo Engine.

It works alongside the Python implementation, exposing supported operations through **pybind11**.

The backend is optional. The library can operate using its Python implementation without requiring the native extension to be installed.

## Project Structure

The C++ implementation is organised into two main directories:

- `include/` — C++ header files containing declarations and interfaces.
- `src/` — C++ source files containing the corresponding implementations.

Header files describe the interfaces provided by the native components, while source files contain their implementation details.

## Python Integration

The native backend is connected to Python using pybind11.

The Python backend management system determines which implementation is used for supported operations.

Three backend modes are available:

| Backend | Behaviour |
|---|---|
| `auto` | Uses the native implementation when a compatible implementation is available; otherwise uses Python. |
| `python` | Forces execution through the Python implementation. |
| `cpp` | Requires a compatible native implementation and raises an error if one is unavailable. |

Not every operation has a native implementation. Unsupported operations remain available through Python where supported.

For details of backend selection and native operation coverage, see [`src/montecarlo/BACKEND.md`](../src/montecarlo/BACKEND.md).

## Random Number Generation

The Python and C++ implementations use different random-number generation mechanisms.

Using the same seed does not guarantee identical random sequences or simulation outputs across the two backends.

Each backend provides reproducible results within its own implementation when the same conditions and seed are used.

## Building the C++ Backend

The native extension is built separately using CMake.

A compatible C++ compiler, CMake and pybind11 are required.

From the project root, configure the C++ build:

```bash
cmake -S cpp -B build/cpp
```

Build the project:

```bash
cmake --build build/cpp --config Release
```

To configure the build without the C++ test suite:

```bash
cmake -S cpp -B build/cpp -DBUILD_TESTING=OFF
```

The compiled extension must be available within the Python package's `montecarlo._cpp` namespace for the Python backend to use it.

## Testing

The C++ test suite checks the native implementation independently.

Run the tests using:

```bash
ctest --test-dir build/cpp --output-on-failure
```

The Python test suite should also be run to check integration between the Python package and the optional native extension.

See the [testing documentation](../docs/testing/index.md) for the wider project testing approach.

## Performance Considerations

The native backend is not guaranteed to outperform the Python implementation.

Python operations may use highly optimised NumPy routines, while native execution can introduce additional overhead through Python-to-C++ bindings and data conversion.

Performance depends on the operation, workload size and implementation. Benchmark results should therefore be used to evaluate performance rather than assuming native execution is always faster.

## Documentation

C++ header files contain Doxygen-style documentation comments, including file descriptions, brief summaries and explanations of important declarations.

The generated C++ API reference documents the native interfaces and implementation.

The main project documentation is maintained using MkDocs. Backend architecture and Python integration are described separately.

## Design Scope

The C++ backend complements the Python implementation rather than replacing it.

Python remains the primary interface, while C++ provides native support for selected simulation and statistical operations.

Optimisation functionality remains implemented in Python.