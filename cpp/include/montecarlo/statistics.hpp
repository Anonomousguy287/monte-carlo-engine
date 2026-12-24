#pragma once

/**
 * @file statistics.hpp
 * @brief Batch and online descriptive statistics.
 *
 * Provides an accumulator for updating summary statistics as observations
 * arrive, alongside functions that calculate statistics from stored samples.
 */

#include <cstddef>
#include <utility>
#include <vector>

namespace montecarlo {

/**
 * @brief Incrementally maintains descriptive statistics without storing observations.
 *
 * Uses online moment updates to maintain the count, mean, and second through
 * fourth central moments. This supports variance, standard deviation,
 * standard error, skewness, and excess kurtosis calculations.
 *
 * Observations must be finite. The accumulator does not retain the original
 * observations, so statistics cannot be recalculated from the raw sample.
 */
class OnlineStatistics {
public:
    /// Constructs an empty statistics accumulator.
    OnlineStatistics() = default;

    /**
     * @brief Adds one observation to the accumulator.
     *
     * @param value Finite observation to add.
     *
     * @throws std::invalid_argument If value is not finite.
     * @throws std::overflow_error If the observation count or moment
     *         calculations overflow.
     */
    void add(double value);

    /**
     * @brief Returns the number of observations accumulated.
     * @return Number of observations.
     */
    std::size_t count() const noexcept;

    /**
     * @brief Returns the arithmetic mean of the observations.
     * @return Current mean.
     * @throws std::invalid_argument If no observations have been added.
     * @throws std::overflow_error If the result cannot be represented as a finite double.
     */
    double mean() const;

    /**
     * @brief Returns the population variance of the observations.
     * @return Population variance, using the observation count as the denominator.
     * @throws std::invalid_argument If no observations have been added.
     * @throws std::overflow_error If the result cannot be represented as a finite double.
     */
    double population_variance() const;

    /**
     * @brief Returns the sample variance of the observations.
     * @return Unbiased sample variance, using count - 1 as the denominator.
     * @throws std::invalid_argument If fewer than two observations have been added.
     * @throws std::overflow_error If the result cannot be represented as a finite double.
     */
    double sample_variance() const;

    /**
     * @brief Returns the sample standard deviation.
     * @return Square root of the sample variance.
     * @throws std::invalid_argument If fewer than two observations have been added.
     * @throws std::overflow_error If the result cannot be represented as a finite double.
     */
    double sample_standard_deviation() const;

    /**
     * @brief Returns the standard error of the sample mean.
     * @return Sample standard deviation divided by the square root of the count.
     * @throws std::invalid_argument If fewer than two observations have been added.
     * @throws std::overflow_error If the result cannot be represented as a finite double.
     */
    double standard_error() const;

    /**
     * @brief Returns the moment-based skewness of the observations.
     * @return Third central moment divided by the population standard deviation cubed.
     *
     * Returns NaN when all observations are identical.
     *
     * @throws std::invalid_argument If fewer than two observations have been added.
     * @throws std::overflow_error If the result cannot be represented as a finite double.
     */
    double skewness() const;

    /**
     * @brief Returns the moment-based excess kurtosis of the observations.
     * @return Fourth central moment divided by the population variance squared,
     *         minus three.
     *
     * Returns NaN when all observations are identical.
     *
     * @throws std::invalid_argument If fewer than two observations have been added.
     * @throws std::overflow_error If the result cannot be represented as a finite double.
     */
    double excess_kurtosis() const;

private:
    std::size_t count_ = 0;
    long double mean_ = 0.0L;
    long double m2_ = 0.0L;
    long double m3_ = 0.0L;
    long double m4_ = 0.0L;
};

/**
 * @brief Calculates population variance from a batch of observations.
 * @param values Non-empty vector of finite observations.
 * @return Population variance, using the number of observations as the denominator.
 * @throws std::invalid_argument If values is empty or contains a non-finite value.
 * @throws std::overflow_error If an intermediate or final result overflows.
 */
double population_variance(const std::vector<double>& values);

/**
 * @brief Calculates unbiased sample variance from a batch of observations.
 * @param values Vector containing at least two finite observations.
 * @return Sample variance, using n - 1 as the denominator.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If an intermediate or final result overflows.
 */
double sample_variance(const std::vector<double>& values);

/**
 * @brief Calculates sample standard deviation from a batch of observations.
 * @param values Vector containing at least two finite observations.
 * @return Square root of the sample variance.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If an intermediate or final result overflows.
 */
double sample_standard_deviation(const std::vector<double>& values);

/**
 * @brief Calculates the standard error of the sample mean.
 * @param values Vector containing at least two finite observations.
 * @return Sample standard deviation divided by the square root of the sample size.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If an intermediate or final result overflows.
 */
double standard_error(const std::vector<double>& values);

/**
 * @brief Calculates a normal-approximation confidence interval for the mean.
 *
 * The interval is calculated as the sample mean plus or minus the supplied
 * z-score multiplied by the standard error.
 *
 * @param values Vector containing at least two finite observations.
 * @param z_score Positive finite normal critical value.
 * @return Pair containing the lower and upper interval bounds.
 * @throws std::invalid_argument If values is invalid or z_score is not
 *         finite and strictly positive.
 * @throws std::overflow_error If the interval calculation overflows.
 */
std::pair<double, double> confidence_interval(
    const std::vector<double>& values,
    double z_score
);

/**
 * @brief Calculates sample covariance between two observation vectors.
 *
 * Corresponding elements are treated as paired observations.
 *
 * @param first First vector of observations.
 * @param second Second vector of observations.
 * @return Sample covariance, using n - 1 as the denominator.
 * @throws std::invalid_argument If either vector is empty, their sizes differ,
 *         fewer than two pairs are supplied, or an observation is non-finite.
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double covariance(
    const std::vector<double>& first,
    const std::vector<double>& second
);

/**
 * @brief Calculates Pearson's linear correlation coefficient.
 *
 * @param first First vector of observations.
 * @param second Second vector of observations.
 * @return Correlation coefficient, clamped to the interval [-1, 1].
 * @throws std::invalid_argument If the vectors are invalid or either vector
 *         has zero sample variance.
 * @throws std::overflow_error If an intermediate or final result overflows.
 */
double correlation(
    const std::vector<double>& first,
    const std::vector<double>& second
);

/**
 * @brief Calculates a quantile using linear interpolation between sorted observations.
 *
 * The interpolation position is probability * (n - 1), where n is the
 * number of observations.
 *
 * @param values Non-empty vector of finite observations.
 * @param probability Quantile probability in the inclusive interval [0, 1].
 * @return Interpolated quantile.
 * @throws std::invalid_argument If values is empty, contains a non-finite
 *         observation, or probability is outside [0, 1] or non-finite.
 * @throws std::overflow_error If the interpolated result is not representable
 *         as a finite double.
 */
double quantile(const std::vector<double>& values, double probability);

/**
 * @brief Calculates the median of a batch of observations.
 * @param values Non-empty vector of finite observations.
 * @return The 0.5 quantile.
 * @throws std::invalid_argument If values is empty or contains a non-finite value.
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double median(const std::vector<double>& values);

/**
 * @brief Calculates a percentile of a batch of observations.
 *
 * The percentile value is converted to a quantile probability by dividing
 * it by 100.
 *
 * @param values Non-empty vector of finite observations.
 * @param percentile_value Percentile in the inclusive interval [0, 100].
 * @return Interpolated percentile.
 * @throws std::invalid_argument If values is invalid or percentile_value
 *         is non-finite or outside [0, 100].
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double percentile(const std::vector<double>& values, double percentile_value);

/**
 * @brief Calculates moment-based skewness from a batch of observations.
 * @param values Non-empty vector of finite observations.
 * @return Third central moment divided by the population standard deviation cubed.
 *         Returns NaN for constant data.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double skewness(const std::vector<double>& values);

/**
 * @brief Calculates moment-based excess kurtosis from a batch of observations.
 * @param values Non-empty vector of finite observations.
 * @return Fourth central moment divided by the population variance squared,
 *         minus three. Returns NaN for constant data.
 * @throws std::invalid_argument If fewer than two observations are supplied
 *         or any observation is non-finite.
 * @throws std::overflow_error If the result cannot be represented as a finite double.
 */
double excess_kurtosis(const std::vector<double>& values);

}