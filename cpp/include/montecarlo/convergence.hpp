#pragma once

#include <cstddef>
#include <vector>

namespace montecarlo {

struct ConvergencePoint {
    std::size_t sample_size;
    double estimate;
    double standard_error;
    double confidence_lower;
    double confidence_upper;
};

std::vector<ConvergencePoint> convergence_history(
    const std::vector<double>& values,
    const std::vector<std::size_t>& checkpoints,
    double z_score
);

double estimate_convergence_rate(
    const std::vector<double>& sample_sizes,
    const std::vector<double>& errors
);

}
