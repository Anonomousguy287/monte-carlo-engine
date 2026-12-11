#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

double estimate_mean(const std::vector<double>& values);
double estimate_pi(std::size_t samples, std::uint64_t seed);

}
