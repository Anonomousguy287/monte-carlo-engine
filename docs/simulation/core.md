# Simulation core

This module defines the shared configuration and random-number infrastructure used by Monte Carlo simulation routines.

## Main components

- **`SimulationConfig`** stores common run settings, including sample count, random seed, confidence level and optional batch size. Configurations are immutable after creation.
- **`SimulationContext`** owns a NumPy random-number generator and manages independent child random streams using `numpy.random.SeedSequence`.
- **`iter_batches`** yields consecutive slices for processing a workload in batches. The final batch may contain fewer samples than the requested batch size.

## Random-number management

A `SimulationContext` provides a central place to manage random-number generation. Supplying a seed allows reproducible random streams, while spawning child contexts provides separate streams for independent simulation tasks.

Reproducibility depends on using the same seed and following the same sequence of random operations. Different child contexts have independent streams, but their generated values are not intended to match the parent's stream.

## Practical considerations

The configuration validates sample counts, seeds, confidence levels and batch sizes. Sample counts and batch sizes must be positive integers, while seeds must be non-negative integers.

Batch iteration only describes how a workload is divided; it does not perform the simulation or process the batches itself. The calling routine is responsible for using the returned slices.

## API reference

See the [Simulation Core API reference](../api/python/simulation-core.md)
for complete class and function documentation.