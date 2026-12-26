/**
 * @file importance_diagnostics.cpp
 * @brief Diagnostics for importance-sampling weights, including concentration and effective-sample-size measures.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/importance_diagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace montecarlo {

namespace {

struct WeightStatistics {
    std::vector<long double> scaled_weights;
    long double scaled_sum = 0.0L;
    long double scaled_squared_sum = 0.0L;
    long double maximum_weight = 0.0L;
};

WeightStatistics calculate_weight_statistics(
    const std::vector<double>& weights
) {
    if (weights.empty()) {
        throw std::invalid_argument(
            "importance weights must not be empty"
        );
    }

    WeightStatistics stats;

    for (double weight : weights) {
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument(
                "importance weights must be finite and non-negative"
            );
        }

        stats.maximum_weight = std::max(
            stats.maximum_weight,
            static_cast<long double>(weight)
        );
    }

    if (stats.maximum_weight == 0.0L) {
        throw std::invalid_argument(
            "at least one importance weight must be positive"
        );
    }

    stats.scaled_weights.reserve(weights.size());

    for (double weight : weights) {
        const long double scaled =
            static_cast<long double>(weight) /
            stats.maximum_weight;

        stats.scaled_weights.push_back(scaled);
        stats.scaled_sum += scaled;
        stats.scaled_squared_sum += scaled * scaled;
    }

    if (
        !std::isfinite(stats.scaled_sum) ||
        !std::isfinite(stats.scaled_squared_sum) ||
        stats.scaled_sum <= 0.0L ||
        stats.scaled_squared_sum <= 0.0L
    ) {
        throw std::overflow_error(
            "importance weight calculation failed"
        );
    }

    return stats;
}

double checked_result(long double value) {
    const double result = static_cast<double>(value);

    if (!std::isfinite(result)) {
        throw std::overflow_error(
            "importance weight result is not finite"
        );
    }

    return result;
}

}

double effective_sample_size(
    const std::vector<double>& importance_weights
) {
    const WeightStatistics stats =
        calculate_weight_statistics(importance_weights);

    const long double ess =
        (stats.scaled_sum * stats.scaled_sum) /
        stats.scaled_squared_sum;

    return checked_result(ess);
}

double max_normalised_weight(
    const std::vector<double>& importance_weights
) {
    const WeightStatistics stats =
        calculate_weight_statistics(importance_weights);

    const long double maximum_normalised =
        1.0L / stats.scaled_sum;

    return checked_result(maximum_normalised);
}

std::vector<double> normalised_importance_weights(
    const std::vector<double>& importance_weights
) {
    const WeightStatistics stats =
        calculate_weight_statistics(importance_weights);

    std::vector<double> result;
    result.reserve(importance_weights.size());

    for (long double weight : stats.scaled_weights) {
        result.push_back(
            checked_result(weight / stats.scaled_sum)
        );
    }

    return result;
}

}