```cpp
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

/**
 * @brief Check whether every value in a vector is finite.
 *
 * An empty vector is considered to contain only finite values.
 *
 * @param values Values to check.
 * @return true if every element is finite; otherwise false.
 */
bool all_finite(const std::vector<double>& values);

/**
 * @brief Validate that every element in a vector is finite.
 *
 * @param values Values to validate.
 * @param parameter_name Name used in the exception message.
 * @throws std::invalid_argument If any element is NaN or infinity.
 */
void validate_finite_values(
    const std::vector<double>& values,
    const std::string& parameter_name
);

/**
 * @brief Calculate a compensated sum using Neumaier summation.
 *
 * Uses a correction term to reduce floating-point rounding error
 * during accumulation. An empty vector produces a sum of zero.
 *
 * @param values Values to sum.
 * @return The compensated sum.
 * @throws std::invalid_argument If any input value is non-finite.
 * @throws std::overflow_error If accumulation or the final result
 *         produces a non-finite value.
 */
double compensated_sum(const std::vector<double>& values);

/**
 * @brief Calculate a compensated arithmetic mean.
 *
 * Divides each input by the number of values before accumulation,
 * reducing the risk of intermediate overflow. Neumaier compensation
 * is used to reduce rounding error.
 *
 * @param values Non-empty collection of finite values.
 * @return The compensated arithmetic mean.
 * @throws std::invalid_argument If the input is empty or contains
 *         a non-finite value.
 * @throws std::overflow_error If accumulation or the final result
 *         produces a non-finite value.
 */
double compensated_mean(const std::vector<double>& values);

/**
 * @brief Validate that a scalar value is finite.
 *
 * @param value Value to validate.
 * @param parameter_name Name used in the exception message.
 * @throws std::invalid_argument If value is NaN or infinity.
 */
void validate_finite(
    double value,
    const std::string& parameter_name
);

/**
 * @brief Validate that a scalar is finite and strictly positive.
 *
 * @param value Value to validate.
 * @param parameter_name Name used in the exception message.
 * @throws std::invalid_argument If value is non-finite or less than
 *         or equal to zero.
 */
void validate_positive(
    double value,
    const std::string& parameter_name
);

/**
 * @brief Validate that a scalar is finite and non-negative.
 *
 * @param value Value to validate.
 * @param parameter_name Name used in the exception message.
 * @throws std::invalid_argument If value is non-finite or negative.
 */
void validate_non_negative(
    double value,
    const std::string& parameter_name
);

/**
 * @brief Validate that a scalar is a valid probability.
 *
 * A valid probability must lie in the inclusive interval [0, 1].
 *
 * @param value Probability value to validate.
 * @param parameter_name Name used in the exception message.
 * @throws std::invalid_argument If value is non-finite or outside
 *         the interval [0, 1].
 */
void validate_probability(
    double value,
    const std::string& parameter_name
);

}
```