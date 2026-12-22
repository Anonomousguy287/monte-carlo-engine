# Backend selection and dispatch

The backend module centralises selection between the Python implementation and the optional pybind11 extension.

The public simulation API remains Python-facing. Native functions are used only where a compatible adapter is supplied; the adapter preserves the public API's handling of NumPy generators, array shapes, Python callbacks and Python-side data structures.

## Backend modes

- `auto` uses a compatible native adapter when the extension and adapter are available; otherwise it uses the Python implementation.
- `python` forces the Python implementation.
- `cpp` requires the native extension and a compatible adapter. It raises an error when either is unavailable rather than silently falling back.

Native runtime exceptions are not converted into a Python retry after native execution has started.

The helpers in this module are internal backend utilities and are not all exported from the top-level `montecarlo` package. Import them from `montecarlo._backend` when required.

::: montecarlo._backend
    options:
      members:
        - validate_backend
        - cpp_available
        - available_backends
        - cpp_function
        - select_backend
        - dispatch
      show_root_heading: true
      show_source: false
