# Native Extension Package

This package namespace is used for compiled Python extension modules that provide access to the native C++ backend.

The extension is built separately from the Python source code and installed or made available within the `montecarlo._cpp` namespace.

## Purpose

The native extension exposes selected C++ implementations to the Python package through **pybind11**.

The Python backend management system uses these implementations when a compatible native operation is available and the selected backend permits it.

The native extension is optional. The library retains its Python implementation when the extension is unavailable.

## Build and Installation

The extension is built from the C++ source tree using CMake.

For build instructions, see the [C++ backend documentation](../../../cpp/README.md).

Once built and made available to the Python package, the extension can be discovered by the backend management system.

## Repository Policy

Compiled extension modules and other locally generated binary artefacts must not be committed to the repository.

These files are build outputs and may vary between operating systems, Python versions, compilers and build configurations.

Only source code, build configuration and relevant documentation should be tracked in version control.