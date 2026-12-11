
#include "montecarlo/variance_reduction.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace montecarlo {

std::vector<double> antithetic_samples(
    std::size_t count,
    std::uint64_t seed
) {
    std::vector<double> values;

    if (count > values.max_size() / 2) {
        throw std::length_error(
            "requested number of antithetic pairs is too large"
        );
    }

    values.reserve(count * 2);

    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> distribution(0.0, 1.0);

    for (std::size_t i = 0; i < count; ++i) {
        const double value = distribution(generator);

        values.push_back(value);
        values.push_back(1.0 - value);
    }

    return values;
}

double estimate_mean_antithetic(
    const std::vector<double>& values
) {
    if (values.empty()) {
        throw std::invalid_argument(
            "values must contain at least one pair"
        );
    }

    if (values.size() % 2 != 0) {
        throw std::invalid_argument(
            "values must contain complete antithetic pairs"
        );
    }

    long double total = 0.0L;

    for (std::size_t i = 0; i < values.size(); i += 2) {
        const double first = values[i];
        const double second = values[i + 1];

        if (!std::isfinite(first) || !std::isfinite(second)) {
            throw std::invalid_argument(
                "all values must be finite"
            );
        }

        const long double pair_mean =
            (static_cast<long double>(first) +
             static_cast<long double>(second)) / 2.0L;

        total += pair_mean;
    }

    const long double number_of_pairs =
        static_cast<long double>(values.size() / 2);

    return static_cast<double>(total / number_of_pairs);
}

}
