# Python / C++ Backend

## Overview

Monte Carlo Engine provides a Python public API with an optional native C++ backend integrated through pybind11. The Python API remains the primary interface; applications do not need to interact directly with the native extension.

Selected functions accept a `backend` argument:

- `"auto"` (default): Uses a compatible native C++ implementation when available; otherwise uses Python.
- `"python"`: Always uses the Python implementation.
- `"cpp"`: Requires a compatible native implementation and raises an error if one is unavailable.

Backend selection is handled centrally so the public Python interface remains consistent regardless of the selected implementation.

## Basic Usage

```python
from montecarlo import normal, uniform, running_mean

samples = normal(size=100_000, backend="auto")

uniform_samples = uniform(
    low=-1.0,
    high=1.0,
    size=10_000,
    backend="cpp",
)

means = running_mean(samples, backend="auto")
```

Not every operation has a native implementation. Only functions that explicitly support backend selection accept the `backend` argument.

## Backend Selection Behaviour

| Backend | Behaviour |
|---|---|
| `auto` | Uses a compatible native implementation when available; otherwise uses Python. |
| `python` | Forces execution through the Python implementation. |
| `cpp` | Requires a compatible native implementation and raises an error if unavailable. |

Automatic fallback occurs during backend selection. Exceptions raised after native execution begins are propagated rather than silently triggering Python execution.

## Native Integration

The C++ extension is implemented in `cpp/` and exposed to Python using pybind11.

The central backend dispatcher manages backend validation, native extension availability, native function lookup, backend selection and dispatch between Python and C++ implementations.

Python functions retain responsibility for their public interfaces, argument handling and validation. Native adapters translate compatible calls into the corresponding C++ functions and validate returned results where necessary.

The native implementation is optional. Python-only installations continue to work without the compiled extension.

## Currently Connected Adapters

The following table records the native adapters documented by the current backend integration. It describes adapter-level support rather than implying that every related operation in the library is implemented in C++.

| Python API | Native binding | Notes |
|---|---|---|
| `normal`, `box_muller` | `normal_samples` | Uses the Box–Muller transform and preserves the requested output shape. |
| `uniform` | `uniform_samples` | Native implementation requires sized output. |
| `exponential` | `exponential_samples` | Converts Python scale to native rate; requires sized output. |
| `estimate_mean` | `estimate_mean`, `estimate_standard_error` | Sampling and user callbacks remain Python-side; native code handles supported summary calculations. |
| `running_mean` | `running_mean_history` | Calculates cumulative means. |
| `running_variance` | `running_variance_history` | Calculates cumulative sample variance (`ddof=1`). |
| `convergence_rate` | `estimate_convergence_rate` | Uses the corresponding log-log slope calculation. |
| `error_vs_sample_size` | `error_vs_sample_size` | Converts native results into the Python return format. |
| `discrete_random_walk` | `simulate_random_walk_1d` | Native implementation supports symmetric positive and negative steps. |
| `brownian_motion` | `simulate_brownian_motion` | Adapts Python time-step arguments to the native interface. |
| `geometric_brownian_motion` | `simulate_geometric_brownian_motion` | Maps Python GBM parameters to native options. |

Some operations have additional restrictions. For example, asymmetric discrete random walks and zero-step paths remain Python-side where the native implementation cannot represent the requested behaviour.

Callback-driven operations, including MCMC algorithms and SDE solvers requiring Python callbacks, remain Python-side unless a compatible native adapter is provided.

An explicit `backend="cpp"` request for an unsupported operation raises an error rather than silently executing Python.

## Random Number Generation

The Python and C++ implementations use separate random-number generation systems. When the native implementation is selected, a seed is obtained from the Python random-number generator and passed to the C++ implementation.

Consequently, reproducibility is supported within each backend when the same seed and equivalent configuration are used, but Python and C++ are not expected to produce identical random-number sequences. Results can therefore differ between backends even when the same initial seed is supplied.

## Testing

Backend integration is tested through the Python and C++ test suites. Tests cover backend selection and validation, Python fallback behaviour, native dispatch, unavailable implementations, native output validation, exception propagation and consistency of supported public API behaviour.

## Current Limitations

The C++ backend supports selected simulation and statistical operations rather than the entire library. Some Python operations do not have compatible native implementations, and Python callbacks cannot be passed directly into native operations without suitable binding support.

Python and C++ use different random-number generation implementations. Native execution is not necessarily faster than Python, particularly where NumPy already provides optimised implementations. Python-to-C++ conversion and binding overhead can also affect performance.

The Python implementation therefore remains the general-purpose execution path, while the C++ backend provides optional native implementations for selected workloads.

## Further Documentation

- [Python package README](https://github.com/Anonomousguy287/monte-carlo-engine/blob/feature/documentation/src/montecarlo/README.md)
- [C++ backend README](https://github.com/Anonomousguy287/monte-carlo-engine/blob/feature/documentation/cpp/README.md)
- [Project architecture](architecture.md)
- [Usage guide](usage.md)
