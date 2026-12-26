#pragma once

/**
 * @file importance_diagnostics.hpp
 * @brief Diagnostics for importance-sampling weights.
 *
 * Provides weight normalisation and measures that help assess how
 * concentrated or informative a set of importance weights is.
 */

#include <vector>

namespace montecarlo {

/**
 * @brief Calculate the effective sample size of importance weights.
 *
 * Uses the standard importance-sampling estimate:
 *
 * ESS = (sum of weights)^2 / sum of squared weights.
 *
 * The calculation rescales the weights by their maximum value before
 * evaluating the expression to improve numerical stability.
 *
 * @param importance_weights Non-empty collection of finite, non-negative
 *        weights, with at least one positive weight.
 * @return Effective sample size.
 * @throws std::invalid_argument If the input is empty, contains a non-finite
 *         or negative weight, or all weights are zero.
 * @throws std::overflow_error If the intermediate calculation or result
 *         cannot be represented as a finite value.
 */
double effective_sample_size(
    const std::vector<double>& importance_weights
);

/**
 * @brief Find the largest weight after normalising the weights to sum to one.
 *
 * Equivalent to the maximum original weight divided by the sum of all
 * original weights. The calculation uses rescaled weights for numerical
 * stability.
 *
 * @param importance_weights Non-empty collection of finite, non-negative
 *        weights, with at least one positive weight.
 * @return Largest normalised weight, in the range (0, 1].
 * @throws std::invalid_argument If the input is empty, contains a non-finite
 *         or negative weight, or all weights are zero.
 * @throws std::overflow_error If the intermediate calculation or result
 *         cannot be represented as a finite value.
 */
double max_normalised_weight(
    const std::vector<double>& importance_weights
);

/**
 * @brief Normalise importance weights so that they sum to one.
 *
 * Each weight is divided by the sum of all weights. The implementation
 * rescales the original weights by their maximum value before normalising
 * to improve numerical stability.
 *
 * @param importance_weights Non-empty collection of finite, non-negative
 *        weights, with at least one positive weight.
 * @return Normalised weights in the same order as the input.
 * @throws std::invalid_argument If the input is empty, contains a non-finite
 *         or negative weight, or all weights are zero.
 * @throws std::overflow_error If the intermediate calculation or any
 *         normalised result cannot be represented as a finite double.
 */
std::vector<double> normalised_importance_weights(
    const std::vector<double>& importance_weights
);

}