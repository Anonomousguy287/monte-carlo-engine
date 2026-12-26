# Random number generation

The random subsystem is declared in `random.hpp` and implemented in `random.cpp`.

`RandomNumberGenerator` wraps a `std::mt19937_64` engine and provides seeded uniform and integer generation, bulk sampling, index sampling, permutations, shuffling, and engine-state save/restore.

`RandomStreamManager` derives deterministic stream seeds from a master seed and stream identifier. This supports independent, repeatable streams for parallel or partitioned workloads.

The C++ generator is not intended to reproduce NumPy's random stream. Equal seeds across Python and C++ therefore do not imply identical samples.

See the generated Doxygen documentation for detailed C++ declarations and member documentation. (Add docs link later)