
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace montecarlo {

class RandomNumberGenerator {
public:
    using result_type = std::mt19937_64::result_type;

    explicit RandomNumberGenerator(std::uint64_t seed);

    std::uint64_t seed() const noexcept;
    void reseed(std::uint64_t seed);

    // Uniform Random Bit Generator interface.
    static constexpr result_type min() noexcept {
        return std::mt19937_64::min();
    }

    static constexpr result_type max() noexcept {
        return std::mt19937_64::max();
    }

    result_type operator()() {
        return generator_();
    }

    double uniform();
    double uniform(double lower, double upper);

    std::int64_t uniform_integer(
        std::int64_t lower,
        std::int64_t upper
    );

    std::vector<double> uniform_samples(std::size_t count);

    std::vector<std::int64_t> uniform_integer_samples(
        std::size_t count,
        std::int64_t lower,
        std::int64_t upper
    );

    std::vector<std::size_t> sample_indices(
        std::size_t population_size,
        std::size_t sample_size
    );

    std::vector<std::size_t> permutation(std::size_t size);

    template <typename T>
    void shuffle(std::vector<T>& values) {
        std::shuffle(values.begin(), values.end(), generator_);
    }

    std::string save_state() const;
    void restore_state(const std::string& state);

private:
    std::uint64_t seed_;
    std::mt19937_64 generator_;
};

std::uint64_t derive_stream_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
) noexcept;

class RandomStreamManager {
public:
    explicit RandomStreamManager(std::uint64_t master_seed);

    std::uint64_t master_seed() const noexcept;
    std::uint64_t seed_for(std::uint64_t stream_id) const noexcept;

    RandomNumberGenerator create_stream(
        std::uint64_t stream_id
    ) const;

    std::vector<RandomNumberGenerator> create_streams(
        std::size_t count
    ) const;

private:
    std::uint64_t master_seed_;
};

std::vector<double> uniform_samples(
    std::size_t count,
    std::uint64_t seed
);

}
