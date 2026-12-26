# Monte Carlo Engine C++ API

The C++ backend provides native implementations of selected computational operations within Monte Carlo Engine.

The native components are written in C++17 and exposed to Python through [pybind11](https://pybind11.readthedocs.io/). They complement the Python interface; they do not provide a native implementation of every operation in the library.

## API Reference

Use the navigation menu to explore the generated reference:

- **Namespaces:** Browse the `montecarlo` namespace and its documented members.
- **Classes:** Explore documented classes, constructors and member functions.
- **Files:** Browse the C++ headers and source files, including their declarations and documentation.

## Project Documentation

The main project documentation covers installation, usage, mathematical foundations, Python API documentation and backend architecture.

- [Main project documentation](../index.html)
- [C++ backend overview](../cpp-reference/index.html)

## Scope

This reference documents the native C++ interfaces and implementation. It is not a reference for the complete Python-facing library, and not all Python operations have corresponding C++ implementations.

For backend selection and Python integration, consult the main project documentation.

This reference is generated from the project's C++ headers and source files using Doxygen.
