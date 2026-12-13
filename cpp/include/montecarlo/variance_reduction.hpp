
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

std::vector<double> antithetic_samples(
    std::size_t count,
    std::uint64_t seed
);

double estimate_mean_antithetic(
    const std::vector<double>& values
);

// Control variates.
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
double effective_sample_size(
    const std::vector<double>& weights
);

double maximum_normalised_weight(
    const std::vector<double>& weights
);

// Stratified sampling.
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

}  // namespace montecarlo
