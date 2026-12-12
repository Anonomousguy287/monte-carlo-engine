
#pragma once

#include <string>
#include <vector>

namespace montecarlo {

// -----------------------------------------------------------------------------
// Finite-value checks
// -----------------------------------------------------------------------------

// Return true if every value is finite.
// An empty vector is considered finite.
bool all_finite(const std::vector<double>& values);

// Throw invalid_argument if any value is non-finite.
void validate_finite_values(
    const std::vector<double>& values,
    const std::string& parameter_name
);

// -----------------------------------------------------------------------------
// Stable accumulation
// -----------------------------------------------------------------------------

// Calculate a compensated sum using Neumaier summation.
// Throws invalid_argument for non-finite inputs and overflow_error
// if the result cannot be represented as a finite double.
double compensated_sum(const std::vector<double>& values);

// Calculate a compensated arithmetic mean.
// Empty input and non-finite values are rejected.
double compensated_mean(const std::vector<double>& values);

// -----------------------------------------------------------------------------
// Scalar validation
// -----------------------------------------------------------------------------

void validate_finite(
    double value,
    const std::string& parameter_name
);

void validate_positive(
    double value,
    const std::string& parameter_name
);

void validate_non_negative(
    double value,
    const std::string& parameter_name
);

void validate_probability(
    double value,
    const std::string& parameter_name
);

} // namespace montecarlo
