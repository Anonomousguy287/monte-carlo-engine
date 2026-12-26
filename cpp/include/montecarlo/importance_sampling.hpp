/**
 * @file importance_sampling.hpp
 * @brief Public interface for weighted importance-sampling estimation.
 *
 * Provides a function for calculating a weighted estimate from sampled
 * observations and their corresponding importance weights.
 */

#pragma once

#include <vector>

namespace montecarlo {

/**
 * @brief Calculate a weighted estimate from observations and importance weights.
 *
 * Multiplies each observation by its corresponding importance weight,
 * sums the weighted observations, and divides by the number of observations.
 *
 * The estimator is calculated as:
 *
 * @f[
 * \hat{\mu} = \frac{1}{N}\sum_{i=1}^{N} x_i w_i
 * @f]
 *
 * where @f$x_i@f$ represents an observation, @f$w_i@f$ its corresponding
 * importance weight, and @f$N@f$ the number of observations.
 *
 * The weights are not normalised by their sum. This function does not
 * calculate a self-normalised importance-sampling estimate.
 *
 * @param values Non-empty collection of finite sampled observations.
 * @param importance_weights Finite, non-negative importance weights.
 *        Must contain the same number of elements as values.
 *
 * @return The weighted sum divided by the number of observations.
 *
 * @throws std::invalid_argument If values is empty, the input vectors
 *         have different sizes, an observation is non-finite, or an
 *         importance weight is non-finite or negative.
 * @throws std::overflow_error If the weighted sum or final estimate
 *         cannot be represented as a finite value.
 */
double estimate_importance_sampling(
    const std::vector<double>& values,
    const std::vector<double>& importance_weights
);

}