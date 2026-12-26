#pragma once

/**
 * @file variance_reduction.hpp
 * @brief Sampling and estimators for variance-reduction techniques.
 *
 * Provides the public interface for antithetic sampling, control variates,
 * importance sampling, importance-weight diagnostics, stratified sampling,
 * and common-random-number comparisons.
 *
 * This header includes the dedicated public headers for control-variate
 * estimation, importance sampling, and importance-weight diagnostics.
 */

#include "montecarlo/control_variates.hpp"
#include "montecarlo/importance_sampling.hpp"
#include "montecarlo/importance_diagnostics.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

/**
 * @brief Generates complementary uniform samples using antithetic variates.
 *
 * Each generated pair contains u and 1 - u, where u is drawn from a
 * uniform distribution on [0, 1).
 *
 * @param count Number of antithetic pairs to generate.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector containing 2 * count values, stored as consecutive pairs.
 * @throws std::length_error If the requested output exceeds the vector's
 *         maximum supported size.
 */
std::vector<double> antithetic_samples(
    std::size_t count,
    std::uint64_t seed
);

/**
 * @brief Estimates the mean using complete antithetic pairs.
 *
 * Each consecutive pair is averaged first, and the returned estimate is
 * the mean of those pair averages.
 *
 * @param values Non-empty vector containing an even number of finite values.
 * @return Mean of the antithetic pair averages.
 * @throws std::invalid_argument If values is empty, has an odd number of
 *         elements, or contains a non-finite value.
 */
double estimate_mean_antithetic(
    const std::vector<double>& values
);

/**
 * @brief Estimates the optimal control-variate coefficient.
 *
 * Calculates the sample covariance between the observations and control
 * values divided by the sample variance of the control values.
 *
 * @param values Observations of the quantity being estimated.
 * @param control_values Paired observations of the control variable.
 * @return Estimated coefficient beta.
 * @throws std::invalid_argument If the vectors are empty, have different
 *         sizes, contain non-finite values, have fewer than two pairs,
 *         or the control values have zero variance.
 * @throws std::overflow_error If the estimated coefficient is outside
 *         the representable double range.
 */
double estimate_optimal_control_beta(
    const std::vector<double>& values,
    const std::vector<double>& control_values
);

/**
 * @brief Calculates importance weights from target and proposal densities.
 *
 * Each weight is calculated as the target density divided by the
 * corresponding proposal density.
 *
 * @param target_densities Target-distribution density values.
 * @param proposal_densities Corresponding proposal-distribution density values.
 * @return Vector of unnormalised importance weights.
 * @throws std::invalid_argument If the vectors are empty, have different
 *         sizes, contain non-finite values, or contain invalid density values.
 * @throws std::overflow_error If a calculated weight is not finite.
 */
std::vector<double> calculate_importance_weights(
    const std::vector<double>& target_densities,
    const std::vector<double>& proposal_densities
);

/**
 * @brief Normalises non-negative importance weights to sum to one.
 *
 * @param weights Non-empty vector of finite, non-negative weights containing
 *        at least one positive value.
 * @return Normalised weights.
 * @throws std::invalid_argument If weights are empty, contain non-finite or
 *         negative values, or contain no positive values.
 */
std::vector<double> normalise_importance_weights(
    const std::vector<double>& weights
);

/**
 * @brief Returns the largest normalised importance weight.
 *
 * @param weights Non-empty vector of finite, non-negative weights containing
 *        at least one positive value.
 * @return Largest weight after normalisation.
 */
double maximum_normalised_weight(
    const std::vector<double>& weights
);

/**
 * @brief Generates samples using one point from each equal-width stratum.
 *
 * The unit interval is divided into count strata. One uniform point is
 * generated within each stratum, and the resulting values are shuffled.
 *
 * @param count Number of stratified samples to generate.
 * @param seed Seed used to initialise the random-number generator.
 * @return Shuffled stratified samples in the unit interval.
 *
 * Returns an empty vector when count is zero.
 */
std::vector<double> stratified_samples(
    std::size_t count,
    std::uint64_t seed
);

/**
 * @brief Calculates paired differences for common-random-number comparisons.
 *
 * Each result is the corresponding value in first minus the value in second.
 *
 * @param first First vector of observations.
 * @param second Second vector of observations.
 * @return Vector of paired differences.
 * @throws std::invalid_argument If the vectors are empty, have different
 *         sizes, or contain non-finite values.
 * @throws std::overflow_error If a difference is outside the double range.
 */
std::vector<double> common_random_number_differences(
    const std::vector<double>& first,
    const std::vector<double>& second
);

/**
 * @brief Estimates the mean paired difference between two simulations.
 *
 * @param first First vector of observations.
 * @param second Second vector of observations.
 * @return Mean of the paired differences, calculated as first minus second.
 * @throws std::invalid_argument If the vectors are empty, have different
 *         sizes, or contain non-finite values.
 * @throws std::overflow_error If a difference or accumulated result overflows.
 */
double estimate_common_random_number_difference(
    const std::vector<double>& first,
    const std::vector<double>& second
);

}