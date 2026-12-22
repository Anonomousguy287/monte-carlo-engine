# Simulation Backend Benchmarks

## Overview

This directory contains benchmarks for comparing the performance of the Monte Carlo engine's Python and C++ backends.

The benchmarks evaluate different implementations of the same simulation operations under matching workload sizes.

The current benchmark script is:

- `benchmark_backends.py`

It compares:

- Python backend implementations, using NumPy where applicable.
- Native C++ implementations exposed through the Python API.

The purpose is to measure backend performance, identify potential bottlenecks, and guide future optimisation.

## Running the Benchmarks

Run the benchmark from the project root:

```bash
python benchmarks/simulation/benchmark_backends.py
```

By default, the script tests the following sample sizes:

- 10,000
- 100,000
- 1,000,000

It performs two warm-up runs and seven timed repetitions for each operation and implementation.

### Optional Arguments

Specify custom sample sizes:

```bash
python benchmarks/simulation/benchmark_backends.py --sizes 10000 100000
```

Change the number of warm-up runs:

```bash
python benchmarks/simulation/benchmark_backends.py --warmups 1
```

Change the number of timed repetitions:

```bash
python benchmarks/simulation/benchmark_backends.py --repeats 5
```

Specify a different CSV output location:

```bash
python benchmarks/simulation/benchmark_backends.py --output path/to/results.csv
```

## Benchmark Results

Results are saved to:

```text
benchmarks/results/backend_benchmarks.csv
```

The CSV contains:

| Column | Description |
|---|---|
| `operation` | Simulation operation being benchmarked |
| `backend` | Python or C++ implementation |
| `sample_size` | Number of samples used |
| `median_seconds` | Median execution time |
| `min_seconds` | Minimum measured execution time |
| `max_seconds` | Maximum measured execution time |
| `repeats` | Number of timed repetitions |
| `speedup_vs_python` | C++ speedup relative to Python, recorded on the C++ row |

Speedup is calculated using:

\[
\text{Speedup} =
\frac{\text{Python median execution time}}
{\text{C++ median execution time}}
\]

A speedup greater than 1.0 indicates that C++ was faster. A value below 1.0 indicates that Python was faster.

## Current Benchmark Coverage

The benchmark currently covers:

| Category | Operations |
|---|---|
| Sampling | Uniform, normal and exponential sampling |
| Parallel operations | Uniform samples, normal samples, mean estimation and Monte Carlo estimation of pi |

Only operations with corresponding Python and C++ implementations are included.

## Limitations

The current benchmark is intended as an initial performance assessment rather than a comprehensive evaluation of numerical computing performance.

Known limitations include:

- **Different random-number generators:** Python and C++ use different random-number generation implementations. The benchmarks compare execution time and output validity rather than requiring identical random samples.
- **NumPy optimisation:** The Python backend uses NumPy's optimised implementations where applicable. NumPy operations already execute much of their work in compiled native code, so C++ is not automatically faster.
- **Binding and conversion overhead:** Python-to-C++ conversion and binding overhead are included in the measurements. This reflects the performance experienced when using the public Python API, but does not isolate the execution time of the underlying C++ algorithms.
- **Limited workload coverage:** Only selected operations with matching backend implementations are currently benchmarked.
- **Hardware dependence:** Results depend on processor architecture, available CPU resources, compiler settings, Python version and installed numerical libraries.
- **Limited statistical analysis:** The current script reports timing measurements but does not perform a comprehensive statistical analysis of performance variation.

Benchmark results should therefore be interpreted as measurements of the current public API implementations on the machine where they were executed.

## Future Improvements

As the Monte Carlo engine develops, the benchmarking framework can be extended to include:

1. **SciPy comparisons:** Compare selected operations against SciPy where equivalent algorithms and workloads are available.
2. **Larger workloads:** Investigate performance across substantially larger sample sizes.
3. **Parallel scaling:** Measure how performance changes with different worker counts and CPU resources.
4. **Memory profiling:** Measure memory consumption and allocation overhead for large simulations.
5. **Algorithm-level benchmarks:** Separate Python binding and data-conversion overhead from the execution time of the underlying C++ algorithms.
6. **Additional simulation methods:** Extend benchmark coverage as additional native C++ implementations become available.
7. **Statistical performance analysis:** Include variability, standard deviation and confidence intervals for timing measurements.

## Purpose

The benchmark suite supports development decisions and helps identify areas where native acceleration provides practical benefits.

Performance optimisation will remain an ongoing process as the engine gains additional simulation methods and more advanced functionality.