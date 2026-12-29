
# Python / C++ Backend

## Overview

Monte Carlo Engine provides a Python public API with an optional native C++ backend, integrated through pybind11.

The Python API remains the primary interface. Applications do not need to interact directly with the native extension.

Selected functions support an optional `backend` argument to control implementation selection:

- `"auto"` (default): Uses a compatible native C++ implementation when available; otherwise uses the Python implementation.
- `"python"`: Always uses the Python implementation.
- `"cpp"`: Requires a compatible native implementation and raises an error if one is unavailable.

Backend selection is handled centrally, allowing the public Python API to remain consistent regardless of which implementation is selected.

## Basic Usage

```python
from montecarlo import normal, uniform, running_mean

# Automatic backend selection
samples = normal(size=100_000, backend="auto")

# Explicit C++ backend selection
uniform_samples = uniform(
    low=-1.0,
    high=1.0,
    size=10_000,
    backend="cpp",
)

# Running statistics
means = running_mean(samples, backend="auto")
```

Not every library operation has a native implementation. Backend selection is only available for functions that explicitly support it.

## Backend Selection Behaviour

| Backend | Behaviour |
|---|---|
| `auto` | Uses a compatible native implementation when available; otherwise falls back to Python. |
| `python` | Forces execution through the Python implementation. |
| `cpp` | Requires a compatible native implementation and raises an error if unavailable. |

For probability distributions, evaluation methods such as `pdf()`, `pmf()` and `cdf()` remain available when the native extension is unavailable. With `backend="auto"`, these operations fall back to their Python implementations; `backend="python"` always uses those implementations. Sampling also remains available through the Python backend. Evaluation methods accept the usual array-like inputs supported by the public API.

Automatic fallback occurs during backend selection. Exceptions raised after native execution begins are propagated rather than silently triggering Python execution.

This ensures that explicitly requesting the C++ backend does not silently execute a different implementation.

## Native Integration

The C++ extension is implemented in the `cpp/` directory and exposed to Python using pybind11.

A central backend dispatcher manages:

- Backend validation.
- Native extension availability.
- Native function lookup.
- Backend selection.
- Dispatch between Python and C++ implementations.

Python functions retain responsibility for their public interfaces, argument handling and validation. Native adapters translate compatible calls into the corresponding C++ functions and validate returned results where necessary.

The native implementation is optional. Python-only installations continue to work without the compiled extension.

## Currently Connected Adapters

The following table documents the native adapters currently connected through the Python interface.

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

Callback-driven operations, including MCMC algorithms and SDE solvers requiring Python callbacks, remain Python-side unless a compatible native adapter is explicitly provided.

An explicit `backend="cpp"` request for an unsupported operation raises an error rather than silently executing Python.

## Random Number Generation

The Python and C++ implementations use separate random-number generation systems.

When the native implementation is selected, a seed is obtained from the Python random-number generator and passed to the C++ implementation.

Consequently:

- Reproducibility is supported within each backend when the same seed and equivalent configuration are used.
- Python and C++ are not expected to produce identical random-number sequences.
- Results can differ between backends even when the same initial seed is supplied.

This distinction is important when comparing simulation results and benchmark performance.

## Testing

Backend integration is tested through the Python and C++ test suites.

Testing covers:

- Backend selection and validation.
- Python fallback behaviour.
- Native function dispatch.
- Handling of unavailable native implementations.
- Validation of native output shapes and values.
- Propagation of exceptions raised during native execution.
- Consistency of supported public API behaviour.

The project also includes tests for the compiled C++ implementation.

## Current Limitations

The C++ backend currently supports selected simulation and statistical operations rather than the entire library.

Important limitations include:

- Some Python operations do not have compatible native implementations.
- Python callbacks cannot be passed directly into native operations without suitable binding support.
- Python and C++ use different random-number generation implementations.
- Native execution is not necessarily faster than the Python backend, particularly where NumPy already provides optimised implementations.
- Python-to-C++ conversion and binding overhead can affect performance.

The Python implementation therefore remains the general-purpose execution path, while the C++ backend provides optional native implementations for selected workloads.

## Further Documentation

- [`README.md`](README.md) — Overview of the Python package and its functionality.
- [`../../README.md`](../../README.md) — Project overview, installation and quick start.
- [`../../cpp/README.md`](../../cpp/README.md) — C++ backend build instructions and development information.
- [`../../docs/architecture.md`](../../docs/architecture.md) — Project architecture and design.
