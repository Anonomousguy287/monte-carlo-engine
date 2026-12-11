#include "montecarlo/estimators.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace montecarlo {

double estimate_mean(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("values must contain at least one item");
    }

    double total = 0.0;

    for (double value : values) {
        total += value;
    }

    return total / static_cast<double>(values.size());
}

double estimate_pi(std::size_t samples, std::uint64_t seed) {
    if (samples == 0) {
        throw std::invalid_argument("samples must be greater than zero");
    }

    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> distribution(0.0, 1.0);

    std::size_t points_inside_circle = 0;

    for (std::size_t i = 0; i < samples; ++i) {
        const double x = distribution(generator);
        const double y = distribution(generator);

        if ((x * x) + (y * y) <= 1.0) {
            ++points_inside_circle;
        }
    }

    return 4.0 * static_cast<double>(points_inside_circle)
        / static_cast<double>(samples);
}

}
