#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace montecarlo {

double sample_variance(const std::vector<double>& values);

double standard_error(const std::vector<double>& values);

std::pair<double, double> confidence_interval(
    const std::vector<double>& values,
    double z_score
);

}