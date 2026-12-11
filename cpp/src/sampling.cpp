
#include "montecarlo/sampling.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace montecarlo {

std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed
) {
    if (!std::isfinite(mean)) {
        throw std::invalid_argument("mean must be finite");
    }

    if (!std::isfinite(standard_deviation) || standard_deviation < 0.0) {
        throw std::invalid_argument(
            "standard_deviation must be finite and non-negative"
        );
    }

    if (standard_deviation == 0.0) {
        return std::vector<double>(count, mean);
    }

    std::mt19937_64 generator(seed);
    std::normal_distribution<double> distribution(
        mean,
        standard_deviation
    );

    std::vector<double> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(distribution(generator));
    }

    return values;
}

std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
) {
    if (!std::isfinite(rate) || rate <= 0.0) {
        throw std::invalid_argument(
            "rate must be finite and greater than zero"
        );
    }

    std::mt19937_64 generator(seed);
    std::exponential_distribution<double> distribution(rate);

    std::vector<double> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(distribution(generator));
    }

    return values;
}

std::vector<std::uint64_t> binomial_samples(
    std::size_t count,
    std::uint64_t trials,
    double probability,
    std::uint64_t seed
) {
    if (!std::isfinite(probability) ||
        probability < 0.0 ||
        probability > 1.0) {
        throw std::invalid_argument(
            "probability must be finite and between zero and one"
        );
    }

    std::mt19937_64 generator(seed);
    std::binomial_distribution<std::uint64_t> distribution(
        trials,
        probability
    );

    std::vector<std::uint64_t> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(distribution(generator));
    }

    return values;
}

std::vector<std::uint64_t> poisson_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
) {
    if (!std::isfinite(rate) || rate <= 0.0) {
        throw std::invalid_argument(
            "rate must be finite and greater than zero"
        );
    }

    std::mt19937_64 generator(seed);
    std::poisson_distribution<std::uint64_t> distribution(rate);

    std::vector<std::uint64_t> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(distribution(generator));
    }

    return values;
}

}
