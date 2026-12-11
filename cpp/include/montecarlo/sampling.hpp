#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed
);

std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
);

std::vector<std::uint64_t> binomial_samples(
    std::size_t count,
    std::uint64_t trials,
    double probability,
    std::uint64_t seed
);

std::vector<std::uint64_t> poisson_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
);

}