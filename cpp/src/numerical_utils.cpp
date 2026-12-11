#include "montecarlo/numerical_utils.hpp"

#include <cmath>
#include <stdexcept>

namespace montecarlo {

bool all_finite(const std::vector<double>& values) {
    for (double value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

double compensated_sum(const std::vector<double>& values) {
    double sum = 0.0;
    double correction = 0.0;

    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "compensated_sum requires all values to be finite."
            );
        }

        const double updated_sum = sum + value;

        if (std::abs(sum) >= std::abs(value)) {
            correction += (sum - updated_sum) + value;
        } else {
            correction += (value - updated_sum) + sum;
        }

        sum = updated_sum;
    }

    const double result = sum + correction;

    if (!std::isfinite(result)) {
        throw std::overflow_error("compensated_sum result is not finite.");
    }

    return result;
}

double compensated_mean(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument(
            "compensated_mean requires at least one value."
        );
    }

    return compensated_sum(values) / static_cast<double>(values.size());
}

void validate_finite(double value, const std::string& parameter_name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(parameter_name + " must be finite.");
    }
}

void validate_positive(double value, const std::string& parameter_name) {
    validate_finite(value, parameter_name);

    if (value <= 0.0) {
        throw std::invalid_argument(parameter_name + " must be positive.");
    }
}

void validate_non_negative(double value, const std::string& parameter_name) {
    validate_finite(value, parameter_name);

    if (value < 0.0) {
        throw std::invalid_argument(
            parameter_name + " must be non-negative."
        );
    }
}

void validate_probability(double value, const std::string& parameter_name) {
    validate_finite(value, parameter_name);

    if (value < 0.0 || value > 1.0) {
        throw std::invalid_argument(
            parameter_name + " must be between 0 and 1 inclusive."
        );
    }
}

}
