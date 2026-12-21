#pragma once

/**
 * @file importance_sampling.hpp
 * @brief Estimation using supplied importance weights.
 *
 * Declares the weighted estimator used when samples have been generated
 * under a proposal distribution rather than the target distribution.
 */

#include <vector>

namespace montecarlo {

/// Compute a weighted estimate from sampled values and corresponding weights.
double estimate_importance_sampling(
    const std::vector<double>& values,
    const std::vector<double>& importance_weights
);

}