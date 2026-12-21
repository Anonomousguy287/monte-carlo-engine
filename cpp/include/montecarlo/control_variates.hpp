#pragma once

/**
 * @file control_variates.hpp
 * @brief Control-variate Monte Carlo estimation.
 *
 * Declares the estimator that adjusts sampled values using a correlated
 * control variable with a known expected value.
 */

#include <vector>

namespace montecarlo {

/// Adjust the sample mean using a control variable with known mean.
double estimate_control_variate(
    const std::vector<double>& values,
    const std::vector<double>& control_values,
    double known_control_mean,
    double beta
);

}