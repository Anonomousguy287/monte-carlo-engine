/**
 * @file importance_sampling.cpp
 * @brief Weighted estimation utilities for importance-sampling observations.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/importance_sampling.hpp"

#include <cmath>
#include <stdexcept>

namespace montecarlo {

double estimate_importance_sampling(
    const std::vector<double>& values,
    const std::vector<double>& importance_weights
) {
    if (values.empty()) {
        throw std::invalid_argument(
            "values must contain at least one observation"
        );
    }

    if (values.size() != importance_weights.size()) {
        throw std::invalid_argument(
            "values and importance_weights must have equal sizes"
        );
    }

    long double weighted_total = 0.0L;

    for (std::size_t i = 0; i < values.size(); ++i) {
        const double value = values[i];
        const double weight = importance_weights[i];

        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "all observations must be finite"
            );
        }

        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument(
                "importance weights must be finite and non-negative"
            );
        }

        weighted_total +=
            static_cast<long double>(value) *
            static_cast<long double>(weight);

        if (!std::isfinite(weighted_total)) {
            throw std::overflow_error(
                "weighted sum is not finite"
            );
        }
    }

    const long double estimate =
        weighted_total / static_cast<long double>(values.size());

    const double result = static_cast<double>(estimate);

    if (!std::isfinite(result)) {
        throw std::overflow_error(
            "importance sampling estimate is not finite"
        );
    }

    return result;
}

}
