
#include "montecarlo/numerical_utils.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace montecarlo {

namespace {

// Check whether a calculated result can be represented as a finite double.
double checked_result(double value, const std::string& operation_name) {
    if (!std::isfinite(value)) {
        throw std::overflow_error(
            operation_name + " produced a non-finite result."
        );
    }

    return value;
}

} // namespace

// -----------------------------------------------------------------------------
// Finite-value checks
// -----------------------------------------------------------------------------

bool all_finite(const std::vector<double>& values) {
    for (double value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }

    return true;
}

void validate_finite_values(
    const std::vector<double>& values,
    const std::string& parameter_name
) {
    if (!all_finite(values)) {
        throw std::invalid_argument(
            parameter_name + " must contain only finite values."
        );
    }
}

// -----------------------------------------------------------------------------
// Compensated summation
// -----------------------------------------------------------------------------

double compensated_sum(const std::vector<double>& values) {
    validate_finite_values(values, "values");

    double sum = 0.0;
    double correction = 0.0;

    for (double value : values) {
        const double updated_sum = sum + value;

        // If the running sum overflows, do not continue with invalid
        // intermediate values.
        if (!std::isfinite(updated_sum)) {
            throw std::overflow_error(
                "compensated_sum overflowed during accumulation."
            );
        }

        // Neumaier compensation: retain the rounding error from
        // the addition, including when the next value is larger
        // in magnitude than the current running sum.
        double rounding_error = 0.0;

        if (std::abs(sum) >= std::abs(value)) {
            rounding_error = (sum - updated_sum) + value;
        } else {
            rounding_error = (value - updated_sum) + sum;
        }

        correction += rounding_error;

        if (!std::isfinite(correction)) {
            throw std::overflow_error(
                "compensated_sum correction overflowed."
            );
        }

        sum = updated_sum;
    }

    return checked_result(
        sum + correction,
        "compensated_sum"
    );
}

// -----------------------------------------------------------------------------
// Compensated mean
// -----------------------------------------------------------------------------

double compensated_mean(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument(
            "compensated_mean requires at least one value."
        );
    }

    validate_finite_values(values, "values");

    // Divide each value before summation. This avoids overflowing the
    // intermediate total when the final arithmetic mean is representable.
    const double divisor = static_cast<double>(values.size());

    double sum = 0.0;
    double correction = 0.0;

    for (double value : values) {
        const double scaled_value = value / divisor;
        const double updated_sum = sum + scaled_value;

        if (!std::isfinite(updated_sum)) {
            throw std::overflow_error(
                "compensated_mean overflowed during accumulation."
            );
        }

        double rounding_error = 0.0;

        if (std::abs(sum) >= std::abs(scaled_value)) {
            rounding_error = (sum - updated_sum) + scaled_value;
        } else {
            rounding_error = (scaled_value - updated_sum) + sum;
        }

        correction += rounding_error;

        if (!std::isfinite(correction)) {
            throw std::overflow_error(
                "compensated_mean correction overflowed."
            );
        }

        sum = updated_sum;
    }

    return checked_result(
        sum + correction,
        "compensated_mean"
    );
}

// -----------------------------------------------------------------------------
// Scalar validation
// -----------------------------------------------------------------------------

void validate_finite(
    double value,
    const std::string& parameter_name
) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(
            parameter_name + " must be finite."
        );
    }
}

void validate_positive(
    double value,
    const std::string& parameter_name
) {
    validate_finite(value, parameter_name);

    if (value <= 0.0) {
        throw std::invalid_argument(
            parameter_name + " must be positive."
        );
    }
}

void validate_non_negative(
    double value,
    const std::string& parameter_name
) {
    validate_finite(value, parameter_name);

    if (value < 0.0) {
        throw std::invalid_argument(
            parameter_name + " must be non-negative."
        );
    }
}

void validate_probability(
    double value,
    const std::string& parameter_name
) {
    validate_finite(value, parameter_name);

    if (value < 0.0 || value > 1.0) {
        throw std::invalid_argument(
            parameter_name + " must be between 0 and 1 inclusive."
        );
    }
}

} // namespace montecarlo
