#pragma once

/**
 * @file numerical_utils.hpp
 * @brief Shared numeric validation and stable accumulation helpers.
 *
 * Provides finite-value and range checks together with compensated
 * summation and mean calculations used by the numerical routines.
 */

#include <string>
#include <vector>

namespace montecarlo {

// Finite-value checks
/// Return true only when every element is finite.
bool all_finite(const std::vector<double>& values);

// Throw invalid_argument if any value is non-finite.
/// Reject a vector containing NaN or infinity.
void validate_finite_values(
    const std::vector<double>& values,
    const std::string& parameter_name
);

// Stable accumulation

// Calculate a compensated sum using Neumaier summation.
// Throws invalid_argument for non-finite inputs and overflow_error
// if the result cannot be represented as a finite double.
double compensated_sum(const std::vector<double>& values);

// Calculate a compensated arithmetic mean.
// Empty input and non-finite values are rejected.
double compensated_mean(const std::vector<double>& values);

// Scalar validation

/// Validate that a scalar is finite.
void validate_finite(
    double value,
    const std::string& parameter_name
);

/// Validate that a scalar is finite and strictly positive.
void validate_positive(
    double value,
    const std::string& parameter_name
);

/// Validate that a scalar is finite and non-negative.
void validate_non_negative(
    double value,
    const std::string& parameter_name
);

/// Validate that a scalar is a probability in [0, 1].
void validate_probability(
    double value,
    const std::string& parameter_name
);

}
