#include "montecarlo/random.hpp"

#include <random>

namespace montecarlo {

std::vector<double> uniform_samples(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> distribution(0.0, 1.0);

    std::vector<double> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(distribution(generator));
    }

    return values;
}

}
