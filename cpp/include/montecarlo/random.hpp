#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

std::vector<double> uniform_samples(std::size_t count, std::uint64_t seed);

}
