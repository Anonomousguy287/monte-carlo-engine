#pragma once

/**
 * @file control_variates.hpp
 * @brief Control-variate Monte Carlo estimation.
 *
 * Declares an estimator that adjusts the sample mean using observations
 * from a correlated control variable whose expected value is known.
 */

#include <vector>

namespace montecarlo {

/**
 * @brief Estimate a mean using the control-variate method.
 *
 * Adjusts the sample mean of `values` using corresponding observations
 * from a control variable with a known expected value.
 *
 * The estimate is calculated as:
 *
 *     mean(values) - beta * (mean(control_values) - known_control_mean)
 *
 * Accumulation is performed using `long double` to reduce intermediate
 * rounding error. The final result is returned as a `double`.
 *
 * @param values Observations of the quantity being estimated. Must be
 * non-empty and contain only finite values.
 * @param control_values Corresponding control-variable observations.
 * Must have the same number of elements as `values`, and all values
 * must be finite.
 * @param known_control_mean Known expected value of the control variable.
 * Must be finite.
 * @param beta Control-variate adjustment coefficient. Must be finite.
 *
 * @return The adjusted estimate of the sample mean.
 *
 * @throws std::invalid_argument If the observations are empty, the
 * vectors have different sizes, or any input value is non-finite.
 * @throws std::overflow_error If the final estimate cannot be represented
 * as a finite `double`.
 *
 * @note This function uses the supplied `beta`; it does not estimate
 * an optimal coefficient from the observations.
 */
double estimate_control_variate(
    const std::vector<double>& values,
    const std::vector<double>& control_values,
    double known_control_mean,
    double beta
);

}