# Python / C++ backend

The public API remains Python. Selected functions accept an optional final
`backend` argument:

- `"auto"` (default): use a compatible native adapter when the extension is
  loaded; otherwise use the Python implementation.
- `"python"`: always use Python.
- `"cpp"`: require a compatible C++ adapter and raise a clear error if one is
  unavailable.

```python
from montecarlo import normal, uniform, exponential, estimate_mean
from montecarlo import running_mean, running_variance, cpp_available

print("C++ loaded:", cpp_available())
x = normal(100_000, backend="auto")
u = uniform(-1.0, 1.0, size=10_000, backend="cpp")
means = running_mean(x, backend="auto")
```

## Currently connected adapters

| Python API | Native binding | Notes |
|---|---|---|
| `normal`, `box_muller` | `normal_samples` | Both use the Box–Muller transform; preserves requested output shape. A NumPy generator supplies a seed to C++. |
| `uniform` | `uniform_samples` | Native path is used for sized output; scalar `size=None` remains Python. |
| `exponential` | `exponential_samples` | Converts Python `scale` to native `rate = 1 / scale`; sized output required. |
| `estimate_mean` | `estimate_mean`, `estimate_standard_error` | Sampling and user callbacks remain Python; native code computes summary statistics. |
| `running_mean` | `running_mean_history` | Same cumulative-mean output. |
| `running_variance` | `running_variance_history` | Cumulative sample variance (ddof=1). |
| `convergence_rate` | `estimate_convergence_rate` | Uses the same log-log slope definition. |
| `error_vs_sample_size` | `error_vs_sample_size` | Adapts native `ErrorPoint` results back to the Python tuple of arrays. |
| `discrete_random_walk` | `simulate_random_walk_1d` | Native adapter is used for symmetric positive/negative step sizes. |
| `brownian_motion` | `simulate_brownian_motion` | Adapts Python `dt` to native duration and returns the native path values. |
| `geometric_brownian_motion` | `simulate_geometric_brownian_motion` | Maps the Python GBM parameters to native options. |

Asymmetric discrete random walks and zero-step paths stay on Python because
the native path functions require positive step counts and the native random
walk options only represent symmetric steps. The callback-driven estimators (except the summary stage of `estimate_mean`),
SDE solvers, MCMC algorithms, and other operations without a
signature-compatible adapter remain Python in `auto` mode. An explicit `backend="cpp"` request for one of
those operations fails rather than silently running Python.

The native extension is optional. `cpp_available()` reports whether it loaded;
`available_backends()` reports the installed choices. Python-only installations
continue to work.

## Random-number behaviour

The Python implementation continues to use the supplied NumPy generator
unchanged. When the native path is selected, one seed is drawn from that
NumPy generator and passed to the C++ RNG. Native and NumPy sequences are not
expected to be bit-for-bit identical; reproducibility is provided within each
backend for a fixed seed/state, not across different RNG implementations.

## Validation

The test suite exercises both the Python fallback and dispatch adapters using
mock native functions. The checked-in compiled extension in the supplied
snapshot targets CPython 3.14; the integration environment used to run this
patch was CPython 3.13, so the real binary could not be loaded there. Re-run
the suite in the project's CPython 3.14 environment to exercise the actual
compiled extension end-to-end.
