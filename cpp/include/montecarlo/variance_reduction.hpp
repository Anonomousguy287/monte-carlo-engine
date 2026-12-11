
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

std::vector<double> antithetic_samples(
    std::size_t count,
    std::uint64_t seed
);

double estimate_mean_antithetic(
    const std::vector<double>& values
);

}
