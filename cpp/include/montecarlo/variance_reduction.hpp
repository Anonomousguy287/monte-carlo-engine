#pragma once

/**
 * @file variance_reduction.hpp
 * @brief Sampling and estimators for variance-reduction techniques.
 *
 * Covers antithetic sampling, control variates, importance weights and their
 * diagnostics, stratified sampling, and common-random-number comparisons.
 */

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

// Antithetic variates: generate paired complementary uniform samples.
std::vector<double> antithetic_samples(
    std::size_t count,
    std::uint64_t seed
);

double estimate_mean_antithetic(
    const std::vector<double>& values
);

// Control variates.
// Control-variate adjustment using a known control-variable mean.
double estimate_control_variate(
    const std::vector<double>& values,
    const std::vector<double>& control_values,
    double known_control_mean,
    double beta
);

double estimate_optimal_control_beta(
    const std::vector<double>& values,
    const std::vector<double>& control_values
);

// Importance sampling.
// Importance-sampling estimates and weight calculations.
double estimate_importance_sampling(
    const std::vector<double>& values,
    const std::vector<double>& weights
);

std::vector<double> calculate_importance_weights(
    const std::vector<double>& target_densities,
    const std::vector<double>& proposal_densities
);

std::vector<double> normalise_importance_weights(
    const std::vector<double>& weights
);

// Importance diagnostics.
// Diagnostics for the concentration of importance weights.
double effective_sample_size(
    const std::vector<double>& weights
);

double maximum_normalised_weight(
    const std::vector<double>& weights
);

// Stratified sampling.
// Stratified sampling and common-random-number comparisons.
std::vector<double> stratified_samples(
    std::size_t count,
    std::uint64_t seed
);

// Common random numbers.
std::vector<double> common_random_number_differences(
    const std::vector<double>& first,
    const std::vector<double>& second
);

double estimate_common_random_number_difference(
    const std::vector<double>& first,
    const std::vector<double>& second
);

}