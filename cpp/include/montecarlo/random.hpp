#pragma once

/**
 * @file random.hpp
 * @brief Seedable random-number generation and deterministic random stream management.
 *
 * Provides a wrapper around the 64-bit Mersenne Twister engine,
 * including uniform sampling, integer sampling, shuffling, state
 * serialisation and reproducible derived random streams.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace montecarlo {

/**
 * @brief Seedable random-number generator based on std::mt19937_64.
 *
 * Provides convenience methods for generating uniform real and integer
 * samples, selecting indices, generating permutations and shuffling
 * vectors. The underlying engine state can be saved and restored.
 *
 * The class also implements the Uniform Random Bit Generator interface,
 * allowing it to be used with standard-library random algorithms.
 */
class RandomNumberGenerator {
public:
    /// Result type produced by the underlying random engine.
    using result_type = std::mt19937_64::result_type;

    /**
     * @brief Constructs a generator using the specified seed.
     * @param seed Initial seed for the random-number engine.
     */
    explicit RandomNumberGenerator(std::uint64_t seed);

    /**
     * @brief Returns the seed currently associated with the generator.
     * @return Stored generator seed.
     */
    std::uint64_t seed() const noexcept;

    /**
     * @brief Resets the generator using a new seed.
     *
     * Resets both the stored seed and the underlying engine state.
     *
     * @param seed New seed.
     */
    void reseed(std::uint64_t seed);

    /**
     * @brief Returns the minimum value supported by the engine.
     * @return Minimum engine result.
     */
    static constexpr result_type min() noexcept {
        return std::mt19937_64::min();
    }

    /**
     * @brief Returns the maximum value supported by the engine.
     * @return Maximum engine result.
     */
    static constexpr result_type max() noexcept {
        return std::mt19937_64::max();
    }

    /**
     * @brief Generates the next raw value from the underlying engine.
     * @return Next engine result.
     */
    result_type operator()() {
        return generator_();
    }

    /**
     * @brief Generates a uniform real sample in the unit interval.
     * @return Random value in [0, 1).
     */
    double uniform();

    /**
     * @brief Generates a uniform real sample within specified bounds.
     *
     * If both bounds are equal, the bound itself is returned.
     *
     * @param lower Inclusive lower bound.
     * @param upper Upper bound.
     * @return Uniformly sampled real value.
     * @throws std::invalid_argument If either bound is non-finite,
     * the lower bound exceeds the upper bound, or the range is non-finite.
     */
    double uniform(double lower, double upper);

    /**
     * @brief Generates a uniform integer sample within inclusive bounds.
     *
     * @param lower Inclusive lower bound.
     * @param upper Inclusive upper bound.
     * @return Uniformly sampled integer.
     * @throws std::invalid_argument If the lower bound exceeds the upper bound.
     */
    std::int64_t uniform_integer(
        std::int64_t lower,
        std::int64_t upper
    );

    /**
     * @brief Generates multiple uniform real samples in the unit interval.
     *
     * @param count Number of samples to generate.
     * @return Vector containing the generated samples.
     */
    std::vector<double> uniform_samples(std::size_t count);

    /**
     * @brief Generates multiple uniform integer samples.
     *
     * @param count Number of samples to generate.
     * @param lower Inclusive lower bound.
     * @param upper Inclusive upper bound.
     * @return Vector containing the generated integers.
     * @throws std::invalid_argument If the lower bound exceeds the upper bound.
     */
    std::vector<std::int64_t> uniform_integer_samples(
        std::size_t count,
        std::int64_t lower,
        std::int64_t upper
    );

    /**
     * @brief Selects distinct indices from a population without replacement.
     *
     * Uses a partial shuffle to select the requested number of indices.
     *
     * @param population_size Number of available indices.
     * @param sample_size Number of indices to select.
     * @return Vector of distinct indices in the range
     * [0, population_size).
     * @throws std::invalid_argument If sample_size exceeds population_size.
     */
    std::vector<std::size_t> sample_indices(
        std::size_t population_size,
        std::size_t sample_size
    );

    /**
     * @brief Generates a random permutation of consecutive indices.
     *
     * @param size Number of indices to permute.
     * @return Shuffled vector containing indices from 0 to size - 1.
     */
    std::vector<std::size_t> permutation(std::size_t size);

    /**
     * @brief Randomly shuffles the elements of a vector in place.
     *
     * Uses the generator's underlying random engine.
     *
     * @tparam T Vector element type.
     * @param values Vector whose elements will be shuffled.
     */
    template <typename T>
    void shuffle(std::vector<T>& values) {
        std::shuffle(values.begin(), values.end(), generator_);
    }

    /**
     * @brief Serialises the current seed and engine state.
     *
     * The returned string can be used to restore the generator to the
     * same state at a later point.
     *
     * @return Serialised generator state.
     * @throws std::runtime_error If serialisation fails.
     */
    std::string save_state() const;

    /**
     * @brief Restores the generator from a serialised state.
     *
     * Restores both the stored seed and underlying engine state.
     *
     * @param state Previously serialised generator state.
     * @throws std::invalid_argument If the state is invalid or contains
     * trailing data.
     */
    void restore_state(const std::string& state);

private:
    std::uint64_t seed_;
    std::mt19937_64 generator_;
};

/**
 * @brief Derives a deterministic seed for an identified random stream.
 *
 * Combines a master seed and stream identifier to produce a reproducible
 * seed. Identical input pairs produce identical derived seeds.
 *
 * @param master_seed Seed shared by the stream family.
 * @param stream_id Identifier of the requested stream.
 * @return Deterministically derived 64-bit seed.
 */
std::uint64_t derive_stream_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
) noexcept;

/**
 * @brief Manages reproducible random streams derived from a master seed.
 *
 * Each stream is identified by an integer ID and receives a deterministic
 * seed derived from the manager's master seed. Streams can therefore be
 * created independently and reproducibly.
 */
class RandomStreamManager {
public:
    /**
     * @brief Constructs a stream manager.
     * @param master_seed Master seed used to derive individual stream seeds.
     */
    explicit RandomStreamManager(std::uint64_t master_seed);

    /**
     * @brief Returns the manager's master seed.
     * @return Master seed.
     */
    std::uint64_t master_seed() const noexcept;

    /**
     * @brief Returns the derived seed for a stream identifier.
     *
     * @param stream_id Identifier of the requested stream.
     * @return Deterministically derived stream seed.
     */
    std::uint64_t seed_for(std::uint64_t stream_id) const noexcept;

    /**
     * @brief Creates a random-number generator for a specified stream.
     *
     * @param stream_id Identifier of the requested stream.
     * @return Generator initialised with the derived stream seed.
     */
    RandomNumberGenerator create_stream(
        std::uint64_t stream_id
    ) const;

    /**
     * @brief Creates multiple random-number generators.
     *
     * Stream identifiers are assigned consecutively, starting at zero.
     *
     * @param count Number of streams to create.
     * @return Vector containing the created generators.
     */
    std::vector<RandomNumberGenerator> create_streams(
        std::size_t count
    ) const;

private:
    std::uint64_t master_seed_;
};

/**
 * @brief Generates uniform samples using a specified seed.
 *
 * Creates a temporary random-number generator and produces the requested
 * number of samples in the unit interval.
 *
 * @param count Number of samples to generate.
 * @param seed Seed used to initialise the generator.
 * @return Vector of uniform random samples in [0, 1).
 */
std::vector<double> uniform_samples(
    std::size_t count,
    std::uint64_t seed
);

}