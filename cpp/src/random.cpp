/**
 * @file random.cpp
 * @brief Seeded random-number generation and deterministic management of independent random streams.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/random.hpp"

#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace montecarlo {

namespace {

std::uint64_t splitmix64(std::uint64_t value) noexcept {
    value += 0x9E3779B97F4A7C15ULL;

    value = (value ^ (value >> 30))
        * 0xBF58476D1CE4E5B9ULL;

    value = (value ^ (value >> 27))
        * 0x94D049BB133111EBULL;

    return value ^ (value >> 31);
}

void validate_uniform_bounds(double lower, double upper) {
    if (!std::isfinite(lower) || !std::isfinite(upper)) {
        throw std::invalid_argument(
            "Uniform distribution bounds must be finite."
        );
    }

    if (lower > upper) {
        throw std::invalid_argument(
            "Uniform distribution lower bound cannot exceed upper bound."
        );
    }
}

void validate_integer_bounds(
    std::int64_t lower,
    std::int64_t upper
) {
    if (lower > upper) {
        throw std::invalid_argument(
            "Integer distribution lower bound cannot exceed upper bound."
        );
    }
}

}

RandomNumberGenerator::RandomNumberGenerator(std::uint64_t seed)
    : seed_(seed),
      generator_(seed) {}

std::uint64_t RandomNumberGenerator::seed() const noexcept {
    return seed_;
}

void RandomNumberGenerator::reseed(std::uint64_t seed) {
    seed_ = seed;
    generator_.seed(seed);
}

double RandomNumberGenerator::uniform() {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    return distribution(generator_);
}

double RandomNumberGenerator::uniform(
    double lower,
    double upper
) {
    validate_uniform_bounds(lower, upper);

    if (lower == upper) {
        return lower;
    }

    if (!std::isfinite(upper - lower)) {
        throw std::invalid_argument(
            "Uniform distribution range must be finite."
        );
    }

    std::uniform_real_distribution<double> distribution(
        lower,
        upper
    );

    return distribution(generator_);
}

std::int64_t RandomNumberGenerator::uniform_integer(
    std::int64_t lower,
    std::int64_t upper
) {
    validate_integer_bounds(lower, upper);

    std::uniform_int_distribution<std::int64_t> distribution(
        lower,
        upper
    );

    return distribution(generator_);
}

std::vector<double> RandomNumberGenerator::uniform_samples(
    std::size_t count
) {
    std::vector<double> values;
    values.reserve(count);

    std::uniform_real_distribution<double> distribution(0.0, 1.0);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(distribution(generator_));
    }

    return values;
}

std::vector<std::int64_t>
RandomNumberGenerator::uniform_integer_samples(
    std::size_t count,
    std::int64_t lower,
    std::int64_t upper
) {
    validate_integer_bounds(lower, upper);

    std::vector<std::int64_t> values;
    values.reserve(count);

    std::uniform_int_distribution<std::int64_t> distribution(
        lower,
        upper
    );

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(distribution(generator_));
    }

    return values;
}

std::vector<std::size_t> RandomNumberGenerator::sample_indices(
    std::size_t population_size,
    std::size_t sample_size
) {
    if (sample_size > population_size) {
        throw std::invalid_argument(
            "Sample size cannot exceed population size."
        );
    }

    std::vector<std::size_t> indices(population_size);
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    for (std::size_t i = 0; i < sample_size; ++i) {
        std::uniform_int_distribution<std::size_t> distribution(
            i,
            population_size - 1
        );

        const std::size_t selected = distribution(generator_);

        std::swap(indices[i], indices[selected]);
    }

    indices.resize(sample_size);
    return indices;
}

std::vector<std::size_t> RandomNumberGenerator::permutation(
    std::size_t size
) {
    std::vector<std::size_t> indices(size);
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    std::shuffle(indices.begin(), indices.end(), generator_);

    return indices;
}

std::string RandomNumberGenerator::save_state() const {
    std::ostringstream stream;

    stream << seed_ << '\n';
    stream << generator_;

    if (!stream) {
        throw std::runtime_error(
            "Failed to serialise random-number generator state."
        );
    }

    return stream.str();
}

void RandomNumberGenerator::restore_state(
    const std::string& state
) {
    std::istringstream stream(state);

    std::uint64_t restored_seed;
    std::mt19937_64 restored_generator;

    if (!(stream >> restored_seed >> restored_generator)) {
        throw std::invalid_argument(
            "Invalid random-number generator state."
        );
    }

    stream >> std::ws;

    if (!stream.eof()) {
        throw std::invalid_argument(
            "Random-number generator state contains trailing data."
        );
    }

    seed_ = restored_seed;
    generator_ = restored_generator;
}

std::uint64_t derive_stream_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
) noexcept {
    const std::uint64_t mixed_stream = splitmix64(
        stream_id + 0x9E3779B97F4A7C15ULL
    );

    return splitmix64(master_seed ^ mixed_stream);
}

RandomStreamManager::RandomStreamManager(
    std::uint64_t master_seed
)
    : master_seed_(master_seed) {}

std::uint64_t RandomStreamManager::master_seed() const noexcept {
    return master_seed_;
}

std::uint64_t RandomStreamManager::seed_for(
    std::uint64_t stream_id
) const noexcept {
    return derive_stream_seed(master_seed_, stream_id);
}

RandomNumberGenerator RandomStreamManager::create_stream(
    std::uint64_t stream_id
) const {
    return RandomNumberGenerator(seed_for(stream_id));
}

std::vector<RandomNumberGenerator>
RandomStreamManager::create_streams(std::size_t count) const {
    std::vector<RandomNumberGenerator> streams;
    streams.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        streams.emplace_back(
            seed_for(static_cast<std::uint64_t>(i))
        );
    }

    return streams;
}

std::vector<double> uniform_samples(
    std::size_t count,
    std::uint64_t seed
) {
    RandomNumberGenerator generator(seed);
    return generator.uniform_samples(count);
}

}
