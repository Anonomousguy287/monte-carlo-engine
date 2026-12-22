# Parallel execution

`parallel.hpp` defines workload partitioning and thread-pool infrastructure.

`ParallelOptions` stores thread-count, chunk-size and seed settings. `WorkRange` represents a half-open range of work. Helper functions resolve thread counts, construct work ranges, choose chunk sizes and derive per-stream seeds.

`ThreadPool` provides task submission through futures. The helper functions wait for submitted tasks and propagate task or submission exceptions rather than silently discarding them.

Thread safety and random-stream ownership should be considered when integrating this infrastructure into higher-level simulation code.
