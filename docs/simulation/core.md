# Simulation core

This module defines the shared configuration and random-number infrastructure used by simulation routines.

`SimulationConfig` stores common run settings. `SimulationContext` owns a NumPy random generator and can derive independent child contexts from its seed sequence. `iter_batches` provides consecutive slices for processing a workload in batches; the final batch may be smaller than the requested batch size.

::: montecarlo.simulation.core
