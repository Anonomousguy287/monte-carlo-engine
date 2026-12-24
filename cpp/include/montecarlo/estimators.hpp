#pragma once

/**
 * @file estimators.hpp
 * @brief Monte Carlo estimators and summary calculations.
 *
 * Provides integration, expected-value and event-probability estimates,
 * descriptive statistics, confidence intervals, and sequential estimation.
 */

#include "montecarlo/random.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace montecarlo {

/**
 * @brief Lower and upper bounds of a confidence interval.
 */
struct ConfidenceInterval {
    double lower; ///< Lower confidence bound.
    double upper; ///< Upper confidence bound.
};

/**
 * @brief Result and stopping information from sequential estimation.
 *
 * The confidence interval is calculated using the supplied z-score and
 * the estimated standard error. Convergence indicates whether the target
 * half-width was reached before the maximum sample count was exhausted.
 */
struct SequentialEstimate {
    double estimate; ///< Estimated mean of the generated samples.
    double standard_error; ///< Estimated standard error of the mean.
    ConfidenceInterval confidence_interval; ///< Estimated confidence interval.
    std::size_t samples_used; ///< Number of samples generated.
    bool converged; ///< Whether the target interval half-width was reached.
};

/**
 * @brief Calculate the arithmetic mean of observed values.
 *
 * Uses compensated summation with extended precision for the accumulation.
 *
 * @param values Non-empty collection of finite observations.
 * @return Arithmetic mean of the observations.
 * @throws std::invalid_argument If values is empty or contains a non-finite value.
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double estimate_mean(const std::vector<double>& values);

/**
 * @brief Estimate pi using random points in the unit square.
 *
 * Samples points uniformly from the unit square and estimates pi as four
 * times the proportion that fall inside the quarter unit circle.
 *
 * @param samples Number of points to generate; must be greater than zero.
 * @param seed Seed used to initialise the random number generator.
 * @return Monte Carlo estimate of pi.
 * @throws std::invalid_argument If samples is zero.
 */
double estimate_pi(std::size_t samples, std::uint64_t seed);

/**
 * @brief Estimate a one-dimensional definite integral using Monte Carlo sampling.
 *
 * Samples uniformly over the integration interval and multiplies the
 * sample mean of the function values by the interval width.
 *
 * @param function Callable that evaluates the integrand.
 * @param lower Finite lower integration bound.
 * @param upper Finite upper integration bound, strictly greater than lower.
 * @param samples Number of samples; must be greater than zero.
 * @param seed Seed used to initialise the random number generator.
 * @return Monte Carlo estimate of the definite integral.
 * @throws std::invalid_argument If the function is empty, the bounds are invalid,
 *         the interval width is not finite, samples is zero, or an integrand
 *         evaluation returns a non-finite value.
 * @throws std::overflow_error If the integral estimate is outside the finite
 *         double range.
 *
 * Exceptions thrown by the supplied function are not caught.
 */
double estimate_integral(
    const std::function<double(double)>& function,
    double lower,
    double upper,
    std::size_t samples,
    std::uint64_t seed
);

/**
 * @brief Estimate a multidimensional definite integral using Monte Carlo sampling.
 *
 * Samples uniformly within the axis-aligned integration region. The sample
 * mean of the function values is multiplied by the volume of that region.
 *
 * @param function Callable that evaluates the integrand at a point.
 * @param lower Finite lower bound for each dimension.
 * @param upper Finite upper bound for each dimension.
 * @param samples Number of samples; must be greater than zero.
 * @param seed Seed used to initialise the random number generator.
 * @return Monte Carlo estimate of the multidimensional integral.
 * @throws std::invalid_argument If the function is empty, the bounds are empty,
 *         their dimensions differ, any bound is non-finite, any lower bound is
 *         not less than its corresponding upper bound, samples is zero, or an
 *         integrand evaluation returns a non-finite value.
 * @throws std::overflow_error If the integration region volume or final estimate
 *         cannot be represented as a finite double.
 *
 * Exceptions thrown by the supplied function are not caught.
 */
double estimate_multidimensional_integral(
    const std::function<double(const std::vector<double>&)>& function,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    std::size_t samples,
    std::uint64_t seed
);

/**
 * @brief Estimate an expected value from sampled observations.
 *
 * This is an alias for estimate_mean.
 *
 * @param sampled_values Non-empty collection of finite observations.
 * @return Arithmetic mean of the sampled values.
 * @throws std::invalid_argument If the input is empty or contains a non-finite value.
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double estimate_expected_value(const std::vector<double>& sampled_values);

/**
 * @brief Estimate the probability of an event from observed outcomes.
 *
 * The estimate is the proportion of outcomes that are true.
 *
 * @param outcomes Non-empty collection of Boolean event outcomes.
 * @return Proportion of outcomes that are true, in the range [0, 1].
 * @throws std::invalid_argument If outcomes is empty.
 */
double estimate_probability_of_event(const std::vector<bool>& outcomes);

/**
 * @brief Calculate the unbiased sample variance.
 *
 * Uses the sum of squared deviations from the sample mean, divided by n - 1.
 *
 * @param values At least two finite observations.
 * @return Sample variance.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If the variance cannot be represented as a finite double.
 */
double estimate_sample_variance(const std::vector<double>& values);

/**
 * @brief Calculate the sample standard deviation.
 *
 * Returns the square root of the unbiased sample variance.
 *
 * @param values At least two finite observations.
 * @return Sample standard deviation.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If the sample variance cannot be represented
 *         as a finite double.
 */
double estimate_standard_deviation(const std::vector<double>& values);

/**
 * @brief Estimate the standard error of the sample mean.
 *
 * Calculates the sample standard deviation divided by the square root of
 * the number of observations.
 *
 * @param values At least two finite observations.
 * @return Estimated standard error of the mean.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If the sample variance cannot be represented
 *         as a finite double.
 */
double estimate_standard_error(const std::vector<double>& values);

/**
 * @brief Estimate a confidence interval for the population mean.
 *
 * Uses the sample mean plus or minus z_score times the estimated standard
 * error. This is a normal-approximation interval.
 *
 * @param values At least two finite observations.
 * @param z_score Finite, strictly positive z-score multiplier.
 * @return Confidence interval with lower and upper bounds.
 * @throws std::invalid_argument If z_score is non-finite or not positive,
 *         or values contains fewer than two observations or a non-finite value.
 * @throws std::overflow_error If the standard-error calculation or interval
 *         margin cannot be represented as a finite double.
 */
ConfidenceInterval estimate_confidence_interval(
    const std::vector<double>& values,
    double z_score
);

/**
 * @brief Calculate the unbiased sample covariance of paired observations.
 *
 * Each element in first is paired with the element at the same index in second.
 *
 * @param first First collection of finite observations.
 * @param second Second collection of finite observations, with the same size.
 * @return Sample covariance of the paired observations.
 * @throws std::invalid_argument If the vectors are empty, have different sizes,
 *         contain non-finite values, or contain fewer than two pairs.
 * @throws std::overflow_error If the covariance cannot be represented as a
 *         finite double.
 */
double estimate_covariance(
    const std::vector<double>& first,
    const std::vector<double>& second
);

/**
 * @brief Calculate the Pearson correlation coefficient of paired observations.
 *
 * The result is clamped to the interval [-1, 1]. Correlation is undefined
 * when either input has zero sample variance.
 *
 * @param first First collection of finite observations.
 * @param second Second collection of finite observations, with the same size.
 * @return Pearson correlation coefficient.
 * @throws std::invalid_argument If the inputs are invalid, contain fewer than
 *         two paired observations, or either input has zero sample variance.
 * @throws std::overflow_error If a required sample variance or covariance
 *         cannot be represented as a finite double.
 */
double estimate_correlation(
    const std::vector<double>& first,
    const std::vector<double>& second
);

/**
 * @brief Calculate the weighted arithmetic mean.
 *
 * Weights must be non-negative, and their total must be positive.
 *
 * @param values Non-empty collection of finite observations.
 * @param weights Finite, non-negative weights matching the size of values.
 * @return Sum of value-weight products divided by the sum of the weights.
 * @throws std::invalid_argument If the vectors are empty, have different sizes,
 *         contain non-finite values, any weight is negative, or all weights
 *         are zero.
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double estimate_weighted_mean(
    const std::vector<double>& values,
    const std::vector<double>& weights
);

/**
 * @brief Estimate a quantile using linear interpolation between sorted observations.
 *
 * The probability must lie in [0, 1]. The endpoints return the minimum and
 * maximum observations respectively.
 *
 * @param values Non-empty collection of finite observations.
 * @param probability Quantile probability in the range [0, 1].
 * @return Estimated quantile.
 * @throws std::invalid_argument If values is empty, contains a non-finite value,
 *         or probability is non-finite or outside [0, 1].
 */
double estimate_quantile(const std::vector<double>& values, double probability);

/**
 * @brief Estimate the median of the supplied observations.
 *
 * Uses estimate_quantile with a probability of 0.5.
 *
 * @param values Non-empty collection of finite observations.
 * @return Estimated median.
 * @throws std::invalid_argument If values is empty or contains a non-finite value.
 */
double estimate_median(const std::vector<double>& values);

/**
 * @brief Calculate the mean of each consecutive batch of observations.
 *
 * The input is divided into complete, non-overlapping batches. The number
 * of observations must be exactly divisible by batch_size.
 *
 * @param values Non-empty collection of finite observations.
 * @param batch_size Number of observations in each batch; must be greater than zero.
 * @return One mean for each batch, in input order.
 * @throws std::invalid_argument If values is empty, contains a non-finite value,
 *         batch_size is zero, or the input size is not divisible by batch_size.
 */
std::vector<double> estimate_batch_means(
    const std::vector<double>& values,
    std::size_t batch_size
);

/**
 * @brief Generate samples until a target confidence-interval half-width is reached.
 *
 * Samples are generated in batches using the supplied sampler and a seeded
 * random number generator. After each batch, the sample mean and standard
 * error are updated and a normal-approximation confidence interval is
 * calculated. The final batch may contain fewer samples than batch_size
 * if maximum_samples is not divisible by batch_size.
 *
 * @param sampler Callable that generates one observation using the supplied
 *        random number generator.
 * @param target_half_width Required positive maximum interval half-width.
 * @param z_score Finite, strictly positive confidence-interval multiplier.
 * @param batch_size Number of samples per batch; must be at least two.
 * @param maximum_samples Maximum number of samples; must be at least batch_size.
 * @param seed Seed used to initialise the random number generator.
 * @return Sequential estimate containing the final estimate, standard error,
 *         confidence interval, number of samples used, and convergence status.
 * @throws std::invalid_argument If the sampler is empty, either numeric
 *         parameter is non-finite or not positive, batch_size is less than two,
 *         maximum_samples is less than batch_size, or the sampler returns a
 *         non-finite value.
 * @throws std::overflow_error If the running mean or sample variance cannot
 *         be represented as a finite double.
 *
 * The convergence flag is true when the estimated interval half-width is
 * no greater than target_half_width. This stopping rule uses an estimated
 * standard error and does not guarantee a particular coverage probability.
 * Exceptions thrown by the supplied sampler are not caught.
 */
SequentialEstimate estimate_sequentially(
    const std::function<double(RandomNumberGenerator&)>& sampler,
    double target_half_width,
    double z_score,
    std::size_t batch_size,
    std::size_t maximum_samples,
    std::uint64_t seed
);

}
