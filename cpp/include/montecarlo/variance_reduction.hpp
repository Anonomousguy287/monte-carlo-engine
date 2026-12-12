#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace montecarlo {

// Generates count pairs (U, 1-U), producing 2 * count values.
std::vector<double> antithetic_samples(std::size_t count, std::uint64_t seed);

double estimate_mean_antithetic(const std::vector<double>& values);

// Control-variate estimate: mean(X - beta * (Y - E[Y])).
double estimate_control_variate(
    const std::vector<double>& values,
    const std::vector<double>& control_values,
    double known_control_mean,
    double beta
);

// Estimates beta as sample_covariance(X, Y) / sample_variance(Y).
double estimate_optimal_control_beta(
    const std::vector<double>& values,
    const std::vector<double>& control_values
);

// Self-normalised importance-sampling estimate: sum(w_i * x_i) / sum(w_i).
double estimate_importance_sampling(
    const std::vector<double>& values,
    const std::vector<double>& weights
);

// Computes target_density(x_i) / proposal_density(x_i).
std::vector<double> calculate_importance_weights(
    const std::vector<double>& target_densities,
    const std::vector<double>& proposal_densities
);

std::vector<double> normalise_importance_weights(
    const std::vector<double>& weights
);

double effective_sample_size(const std::vector<double>& weights);
double maximum_normalised_weight(const std::vector<double>& weights);

// Generates one uniformly distributed point in each equal-width stratum.
std::vector<double> stratified_samples(std::size_t count, std::uint64_t seed);

// Paired differences support common-random-number comparisons.
std::vector<double> common_random_number_differences(
    const std::vector<double>& first,
    const std::vector<double>& second
);
double estimate_common_random_number_difference(
    const std::vector<double>& first,
    const std::vector<double>& second
);

}  // namespace montecarlo
