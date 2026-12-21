/**
 * @file control_variates.cpp
 * @brief Control-variate estimation using supplied control observations and a known control mean.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/control_variates.hpp"

#include <cmath>
#include <stdexcept>

namespace montecarlo {

double estimate_control_variate(
    const std::vector<double>& values,
    const std::vector<double>& control_values,
    double known_control_mean,
    double beta
) {
    if (values.empty()) {
        throw std::invalid_argument(
            "values must contain at least one observation"
        );
    }

    if (values.size() != control_values.size()) {
        throw std::invalid_argument(
            "values and control_values must have equal sizes"
        );
    }

    if (!std::isfinite(known_control_mean)) {
        throw std::invalid_argument(
            "known_control_mean must be finite"
        );
    }

    if (!std::isfinite(beta)) {
        throw std::invalid_argument(
            "beta must be finite"
        );
    }

    long double values_total = 0.0L;
    long double control_total = 0.0L;

    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i]) ||
            !std::isfinite(control_values[i])) {
            throw std::invalid_argument(
                "all observations must be finite"
            );
        }

        values_total += static_cast<long double>(values[i]);
        control_total += static_cast<long double>(control_values[i]);
    }

    const long double sample_count =
        static_cast<long double>(values.size());

    const long double values_mean = values_total / sample_count;
    const long double control_mean = control_total / sample_count;

    const long double estimate =
        values_mean -
        static_cast<long double>(beta) *
        (control_mean - static_cast<long double>(known_control_mean));

    const double result = static_cast<double>(estimate);

    if (!std::isfinite(result)) {
        throw std::overflow_error(
            "control variate estimate is not finite"
        );
    }

    return result;
}

}
