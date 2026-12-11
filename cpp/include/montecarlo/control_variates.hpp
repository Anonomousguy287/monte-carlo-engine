
#pragma once

#include <vector>

namespace montecarlo {

double estimate_control_variate(
    const std::vector<double>& values,
    const std::vector<double>& control_values,
    double known_control_mean,
    double beta
);

}
