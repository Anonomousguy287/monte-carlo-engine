#include "montecarlo/variance_reduction.hpp"

#include "montecarlo/random.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace montecarlo {
namespace {

void validate_finite_values(const std::vector<double>& values, const char* name) {
    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string(name) + " must contain only finite values");
        }
    }
}

void validate_same_nonzero_size(
    const std::vector<double>& first,
    const std::vector<double>& second,
    const char* message
) {
    if (first.empty() || first.size() != second.size()) {
        throw std::invalid_argument(message);
    }
}

long double sum_values(const std::vector<double>& values) {
    long double total = 0.0L;
    for (double value : values) {
        total += static_cast<long double>(value);
    }
    if (!std::isfinite(total)) {
        throw std::overflow_error("accumulated value is outside the supported numeric range");
    }
    return total;
}

std::vector<double> validated_nonnegative_weights(const std::vector<double>& weights) {
    if (weights.empty()) {
        throw std::invalid_argument("weights must not be empty");
    }
    validate_finite_values(weights, "weights");
    for (double weight : weights) {
        if (weight < 0.0) {
            throw std::invalid_argument("weights must be non-negative");
        }
    }
    const long double total = sum_values(weights);
    if (!(total > 0.0L)) {
        throw std::invalid_argument("at least one weight must be positive");
    }
    return weights;
}

}  // namespace

std::vector<double> antithetic_samples(std::size_t count, std::uint64_t seed) {
    std::vector<double> values;
    if (count > values.max_size() / 2) {
        throw std::length_error("requested number of antithetic pairs is too large");
    }
    values.reserve(count * 2);
    RandomNumberGenerator generator(seed);
    for (std::size_t i = 0; i < count; ++i) {
        const double value = generator.uniform();
        values.push_back(value);
        values.push_back(1.0 - value);
    }
    return values;
}

double estimate_mean_antithetic(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("values must contain at least one pair");
    }
    if (values.size() % 2 != 0) {
        throw std::invalid_argument("values must contain complete antithetic pairs");
    }
    validate_finite_values(values, "values");
    long double total = 0.0L;
    for (std::size_t i = 0; i < values.size(); i += 2) {
        total += (static_cast<long double>(values[i]) +
                  static_cast<long double>(values[i + 1])) / 2.0L;
    }
    return static_cast<double>(total / static_cast<long double>(values.size() / 2));
}

double estimate_control_variate(
    const std::vector<double>& values,
    const std::vector<double>& control_values,
    double known_control_mean,
    double beta
) {
    validate_same_nonzero_size(values, control_values,
                               "values and control_values must have the same non-zero size");
    if (!std::isfinite(known_control_mean) || !std::isfinite(beta)) {
        throw std::invalid_argument("known_control_mean and beta must be finite");
    }
    validate_finite_values(values, "values");
    validate_finite_values(control_values, "control_values");
    long double total = 0.0L;
    for (std::size_t i = 0; i < values.size(); ++i) {
        total += static_cast<long double>(values[i]) -
                 static_cast<long double>(beta) *
                 (static_cast<long double>(control_values[i]) - known_control_mean);
    }
    const long double result = total / static_cast<long double>(values.size());
    if (!std::isfinite(result) ||
        std::abs(result) > static_cast<long double>(std::numeric_limits<double>::max())) {
        throw std::overflow_error("control-variate estimate is outside the double range");
    }
    return static_cast<double>(result);
}

double estimate_optimal_control_beta(
    const std::vector<double>& values,
    const std::vector<double>& control_values
) {
    validate_same_nonzero_size(values, control_values,
                               "values and control_values must have the same non-zero size");
    if (values.size() < 2) {
        throw std::invalid_argument("at least two paired observations are required to estimate beta");
    }
    validate_finite_values(values, "values");
    validate_finite_values(control_values, "control_values");
    const long double n = static_cast<long double>(values.size());
    const long double mean_x = sum_values(values) / n;
    const long double mean_y = sum_values(control_values) / n;
    long double covariance_numerator = 0.0L;
    long double variance_numerator = 0.0L;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const long double dx = static_cast<long double>(values[i]) - mean_x;
        const long double dy = static_cast<long double>(control_values[i]) - mean_y;
        covariance_numerator += dx * dy;
        variance_numerator += dy * dy;
    }
    if (!(variance_numerator > 0.0L)) {
        throw std::invalid_argument("control_values must have non-zero variance");
    }
    const long double beta = covariance_numerator / variance_numerator;
    if (!std::isfinite(beta) ||
        std::abs(beta) > static_cast<long double>(std::numeric_limits<double>::max())) {
        throw std::overflow_error("estimated control-variate beta is outside the double range");
    }
    return static_cast<double>(beta);
}

double estimate_importance_sampling(
    const std::vector<double>& values,
    const std::vector<double>& weights
) {
    validate_same_nonzero_size(values, weights,
                               "values and weights must have the same non-zero size");
    validate_finite_values(values, "values");
    const auto valid_weights = validated_nonnegative_weights(weights);
    long double weighted_total = 0.0L;
    for (std::size_t i = 0; i < values.size(); ++i) {
        weighted_total += static_cast<long double>(values[i]) * valid_weights[i];
    }
    const long double result = weighted_total / sum_values(valid_weights);
    if (!std::isfinite(result) ||
        std::abs(result) > static_cast<long double>(std::numeric_limits<double>::max())) {
        throw std::overflow_error("importance-sampling estimate is outside the double range");
    }
    return static_cast<double>(result);
}

std::vector<double> calculate_importance_weights(
    const std::vector<double>& target_densities,
    const std::vector<double>& proposal_densities
) {
    validate_same_nonzero_size(target_densities, proposal_densities,
                               "density vectors must have the same non-zero size");
    validate_finite_values(target_densities, "target_densities");
    validate_finite_values(proposal_densities, "proposal_densities");
    std::vector<double> weights;
    weights.reserve(target_densities.size());
    for (std::size_t i = 0; i < target_densities.size(); ++i) {
        const double target = target_densities[i];
        const double proposal = proposal_densities[i];
        if (target < 0.0 || proposal <= 0.0) {
            throw std::invalid_argument("target densities must be non-negative and proposal densities positive");
        }
        const double weight = target / proposal;
        if (!std::isfinite(weight)) {
            throw std::overflow_error("importance weight is outside the supported numeric range");
        }
        weights.push_back(weight);
    }
    return weights;
}

std::vector<double> normalise_importance_weights(const std::vector<double>& weights) {
    const auto valid_weights = validated_nonnegative_weights(weights);
    const long double total = sum_values(valid_weights);
    std::vector<double> normalised;
    normalised.reserve(weights.size());
    for (double weight : valid_weights) {
        normalised.push_back(static_cast<double>(static_cast<long double>(weight) / total));
    }
    return normalised;
}

double effective_sample_size(const std::vector<double>& weights) {
    const auto valid_weights = validated_nonnegative_weights(weights);
    long double sum = 0.0L;
    long double sum_squares = 0.0L;
    for (double weight : valid_weights) {
        const long double value = weight;
        sum += value;
        sum_squares += value * value;
    }
    if (!(sum_squares > 0.0L) || !std::isfinite(sum_squares)) {
        throw std::overflow_error("squared importance weights are outside the supported numeric range");
    }
    return static_cast<double>((sum * sum) / sum_squares);
}

double maximum_normalised_weight(const std::vector<double>& weights) {
    const auto normalised = normalise_importance_weights(weights);
    return *std::max_element(normalised.begin(), normalised.end());
}

std::vector<double> stratified_samples(std::size_t count, std::uint64_t seed) {
    if (count == 0) {
        return {};
    }
    std::vector<double> values;
    values.reserve(count);
    RandomNumberGenerator generator(seed);
    const long double strata = static_cast<long double>(count);
    for (std::size_t i = 0; i < count; ++i) {
        const long double point = (static_cast<long double>(i) + generator.uniform()) / strata;
        values.push_back(static_cast<double>(point));
    }
    generator.shuffle(values);
    return values;
}

std::vector<double> common_random_number_differences(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    validate_same_nonzero_size(first, second,
                               "input vectors must have the same non-zero size");
    validate_finite_values(first, "first");
    validate_finite_values(second, "second");
    std::vector<double> differences;
    differences.reserve(first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        const long double difference = static_cast<long double>(first[i]) - second[i];
        if (!std::isfinite(difference) ||
            std::abs(difference) > static_cast<long double>(std::numeric_limits<double>::max())) {
            throw std::overflow_error("paired difference is outside the double range");
        }
        differences.push_back(static_cast<double>(difference));
    }
    return differences;
}

double estimate_common_random_number_difference(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    const auto differences = common_random_number_differences(first, second);
    return static_cast<double>(sum_values(differences) /
                               static_cast<long double>(differences.size()));
}

}  // namespace montecarlo
