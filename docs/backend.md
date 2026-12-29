# Python / C++ Backend

## Overview

Monte Carlo Engine provides a Python public API with an optional native C++ backend integrated through pybind11. The Python API remains the primary interface; applications do not need to interact directly with the native extension.

Selected functions accept a `backend` argument:

- `"auto"` (default): Uses a compatible native C++ implementation when available; otherwise uses Python.
- `"python"`: Forces execution through the Python implementation.
- `"cpp"`: Requires a compatible native implementation and raises an error if one is unavailable.

Backend selection is handled centrally so that the public Python interface remains consistent regardless of the selected implementation.

The C++ backend is optional. Python-only installations continue to work without the compiled extension.

## Basic Usage

```python
from montecarlo import normal, uniform, running_mean
from montecarlo.simulation.parallel import parallel_mean

samples = normal(size=100_000, backend="auto")

uniform_samples = uniform(
    low=-1.0,
    high=1.0,
    size=10_000,
    backend="cpp",
)

means = running_mean(samples, backend="auto")

average = parallel_mean(samples, backend="cpp")
```

Not every operation has a native implementation. Only functions that explicitly support backend selection accept the `backend` argument.

## Backend Selection Behaviour

| Backend | Behaviour |
|---|---|
| `auto` | Uses a compatible native implementation when available; otherwise uses Python. |
| `python` | Forces execution through the Python implementation. |
| `cpp` | Requires a compatible native implementation and raises an error if unavailable or unsupported. |

Automatic fallback occurs during backend selection. Exceptions raised after native execution begins are propagated rather than silently triggering Python execution.

An explicit C++ request therefore does not silently run an unsupported operation using Python.

## Native Integration

The C++ extension is implemented in `cpp/` and exposed to Python using pybind11.

The central backend dispatcher manages backend validation, native extension availability, native function lookup, backend selection and dispatch between Python and C++ implementations.

Python functions retain responsibility for their public interfaces, argument handling and validation. Native adapters translate supported calls into the corresponding C++ functions and validate returned results where necessary.

The native implementation is optional, and the Python implementation remains available as the general-purpose execution path.

## Currently Connected Adapters

The following table describes the native adapters connected to the Python API. It records adapter-level support rather than implying that every related operation in the library is implemented in C++.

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
| `parallel_uniform_samples` | `parallel_uniform_samples` | Generates samples using native parallel execution. |
| `parallel_normal_samples` | `parallel_normal_samples` | Generates normally distributed samples using native parallel execution. |
| `parallel_mean` | `parallel_estimate_mean` | Accepts array-like input. The binding uses a NumPy buffer and a pointer-based C++ reduction to avoid an unnecessary Python-list conversion for compatible arrays. |
| `parallel_pi` | `parallel_estimate_pi` | Performs Monte Carlo estimation of pi using native parallel execution. |

Some operations have additional restrictions. For example, asymmetric discrete random walks and zero-step paths remain Python-side where the native implementation cannot represent the requested behaviour.

Callback-driven operations, including MCMC algorithms and SDE solvers requiring Python callbacks, remain Python-side unless a compatible native adapter is provided.

## NumPy and Native Data Handling

The `parallel_mean` adapter accepts array-like input through the public Python API. Its native binding accepts a one-dimensional NumPy-compatible array, requesting a contiguous `double` buffer where necessary.

The C++ implementation operates directly on the array data through a pointer-based reduction overload. This avoids converting a NumPy array into a Python list and then copying the list into a C++ vector.

Inputs that are not already contiguous or do not have the required data type may still require conversion by the binding. This is handled by the NumPy binding interface.

## Random Number Generation

The Python and C++ implementations use separate random-number generation systems. When a native implementation is selected, a seed is obtained from the Python random-number generator and passed to the C++ implementation.

Reproducibility is supported within each backend when the same seed and equivalent configuration are used. Python and C++ are not expected to produce identical random-number sequences, so results can differ between backends even when the same initial seed is supplied.

## Performance Considerations

The C++ backend is not automatically faster than the Python implementation.

The Python implementation uses NumPy for many numerical operations. NumPy already performs much of this work in optimised native code, which can make it faster than a C++ implementation accessed through Python bindings.

Native execution can also introduce costs from:

- Python-to-C++ dispatch and argument conversion.
- Allocation and copying of input or output data.
- Thread-pool creation and shutdown.
- Parallel scheduling overhead for relatively small workloads.

The benchmark suite measures selected public API operations to compare these costs under different workload sizes. Results are hardware- and workload-dependent and should guide optimisation decisions rather than assumptions about language performance.

## Testing

Backend integration is tested through the Python and C++ test suites. Tests cover backend selection and validation, Python fallback behaviour, native dispatch, unavailable implementations, native output validation, exception propagation and supported public API behaviour.

The parallel mean adapter also has coverage for NumPy arrays, Python lists, non-contiguous arrays and invalid inputs.

## Current Limitations

The C++ backend supports selected simulation and statistical operations rather than the entire library. Some Python operations do not have compatible native implementations, and Python callbacks cannot be passed directly into native operations without suitable binding support.

Python and C++ use different random-number generation implementations. Native execution is not necessarily faster than Python, particularly where NumPy already provides optimised implementations.

The Python implementation therefore remains the general-purpose execution path, while the C++ backend provides optional native implementations for selected workloads.

## Further Documentation

- [Python package README](https://github.com/Anonomousguy287/monte-carlo-engine/blob/feature/documentation/src/montecarlo/README.md)
- [C++ backend README](https://github.com/Anonomousguy287/monte-carlo-engine/blob/feature/documentation/cpp/README.md)
- [Project architecture](architecture.md)
- [Usage guide](usage.md)
