# Parallel simulation

This module provides utilities for independent random streams, batch-based simulation and parallel estimation.

It supports serial, thread and process execution for callback-based simulation workloads, alongside parallel sampling and array-estimation operations that may use the optional native C++ backend.

## Independent random streams

`spawn_generators` creates multiple NumPy random-number generators from independent child seed sequences.

Providing the same seed and number of streams reproduces the same collection of random streams. This allows separate simulation tasks to generate random numbers independently without sharing a single generator.

## Batch simulation

`batch_simulation` divides a total sample count into batches and executes a supplied callback for each batch.

The callback must accept:

```python
function(batch_samples, rng)
```

Each batch receives its own random-number generator. The final batch may contain fewer samples than the requested batch size.

Supported execution modes are:

- **Serial:** Executes batches sequentially.
- **Thread:** Executes batches using a thread pool.
- **Process:** Executes batches using a process pool.

Results are returned in batch order, regardless of the order in which parallel tasks finish.

Process execution requires callbacks and their arguments to be serialisable by the multiprocessing environment.

## Parallel estimation

`parallel_estimate_mean` estimates an expected value using independent worker tasks. Each worker performs a Monte Carlo mean estimation, and the resulting estimates are combined using pooled sample variance.

This callback-based estimator uses Python execution and supports serial, thread and process modes.

The module also provides array-based operations:

- `parallel_uniform_samples` generates uniform random samples.
- `parallel_normal_samples` generates normally distributed samples.
- `parallel_mean` calculates the mean of an existing one-dimensional array.
- `parallel_pi` estimates pi using Monte Carlo sampling in the unit square.

These operations support backend selection where a compatible native implementation is available.

## Practical considerations and limitations

Parallel execution introduces overhead from task scheduling, data transfer and worker management. For small workloads, serial execution may be faster.

Thread execution may be limited by Python's Global Interpreter Lock for CPU-bound Python callbacks. Process execution can provide parallel CPU execution but introduces serialisation and process-management overhead.

Independent random streams support reproducibility, but Python and C++ backends do not necessarily produce identical random-number sequences. Reproducibility also depends on using the same seed and execution configuration.

The callback-based `parallel_estimate_mean` combines worker estimates using pooled sample variance and reports a normal-approximation confidence interval. Its accuracy still depends on the underlying sampling assumptions and the number of observations.

## API reference

::: montecarlo.simulation.parallel