# Parallel simulation

This module provides utilities for independent random streams, batch-based simulation and parallel estimation.

`batch_simulation` accepts a simulation callback with the documented `(batch_samples, rng)` interface and supports serial, thread and process execution. The callback-based `parallel_estimate_mean` is Python-based. Other parallel sampling and array-estimation operations may expose backend selection where a compatible native adapter exists.

::: montecarlo.simulation.parallel
