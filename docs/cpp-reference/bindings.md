# Python bindings

`cpp/bindings.cpp` defines the `_core` Python extension using pybind11. It includes the native headers and exposes selected C++ classes and functions to Python.

The bindings include native random-number generators and stream management, sampling functions, estimators, variance-reduction and importance-sampling functions, statistics, distribution functions, numerical utilities, convergence diagnostics, parallel helpers and stochastic-process routines.

Not every C++ declaration is necessarily exposed to Python. The binding file is the source of truth for the Python-visible native surface.

The Python backend dispatcher remains responsible for choosing a compatible native adapter. Native C++ availability alone does not mean every Python operation can run natively.
