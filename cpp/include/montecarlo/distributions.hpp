#pragma once

/**
 * @file distributions.hpp
 * @brief Probability density, cumulative distribution, and moment functions.
 *
 * Provides analytical calculations for continuous and discrete probability
 * distributions supported by the C++ backend.
 *
 * Probability density functions (PDFs) describe continuous distributions.
 * Probability mass functions (PMFs) describe discrete distributions.
 * Cumulative distribution functions (CDFs) return P(X <= x), including
 * the supplied value for discrete distributions.
 *
 * Distribution moment functions return the mean, variance, skewness and
 * excess kurtosis where defined. Some moments may be NaN or infinity
 * when the corresponding mathematical moment does not exist.
 */

namespace montecarlo {

/**
 * @brief The first four standard moments reported by distribution helpers.
 *
 * Contains the theoretical mean, variance, skewness and excess kurtosis
 * of a probability distribution.
 *
 * @note Depending on the distribution parameters, some moments may be
 * undefined and represented by NaN or infinity.
 */
struct DistributionMoments {
    double mean;           ///< Theoretical mean.
    double variance;       ///< Theoretical variance.
    double skewness;       ///< Theoretical skewness.
    double excess_kurtosis; ///< Theoretical excess kurtosis.
};

// Uniform distribution

/**
 * @brief Evaluate the uniform probability density function.
 *
 * Returns the constant density on the interval [lower, upper], and zero
 * outside that interval.
 *
 * @param x Point at which to evaluate the density.
 * @param lower Finite lower interval boundary.
 * @param upper Finite upper interval boundary, strictly greater than lower.
 * @return Probability density at x.
 * @throws std::invalid_argument If an input is non-finite or lower >= upper.
 */
double uniform_pdf(double x, double lower, double upper);

/**
 * @brief Evaluate the uniform cumulative distribution function.
 *
 * Returns zero at or below the lower boundary, one at or above the upper
 * boundary, and the linearly interpolated probability between them.
 *
 * @param x Point at which to evaluate the CDF.
 * @param lower Finite lower interval boundary.
 * @param upper Finite upper interval boundary, strictly greater than lower.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If an input is non-finite or lower >= upper.
 */
double uniform_cdf(double x, double lower, double upper);

/**
 * @brief Calculate the theoretical moments of a uniform distribution.
 *
 * @param lower Finite lower interval boundary.
 * @param upper Finite upper interval boundary, strictly greater than lower.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If either boundary is non-finite or
 * lower >= upper.
 */
DistributionMoments uniform_moments(double lower, double upper);

// Normal distribution

/**
 * @brief Evaluate the normal probability density function.
 *
 * @param x Point at which to evaluate the density.
 * @param mean Distribution mean; must be finite.
 * @param standard_deviation Positive, finite standard deviation.
 * @return Probability density at x.
 * @throws std::invalid_argument If an input is non-finite or the standard
 * deviation is not positive.
 */
double normal_pdf(double x, double mean, double standard_deviation);

/**
 * @brief Evaluate the normal cumulative distribution function.
 *
 * @param x Point at which to evaluate the CDF.
 * @param mean Distribution mean; must be finite.
 * @param standard_deviation Positive, finite standard deviation.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If an input is non-finite or the standard
 * deviation is not positive.
 */
double normal_cdf(double x, double mean, double standard_deviation);

/**
 * @brief Calculate the theoretical moments of a normal distribution.
 *
 * @param mean Finite distribution mean.
 * @param standard_deviation Positive, finite standard deviation.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If the mean is non-finite or the standard
 * deviation is not positive and finite.
 */
DistributionMoments normal_moments(double mean, double standard_deviation);

// Exponential distribution

/**
 * @brief Evaluate the exponential probability density function.
 *
 * Returns zero for negative x.
 *
 * @param x Point at which to evaluate the density.
 * @param rate Positive, finite rate parameter.
 * @return Probability density at x.
 * @throws std::invalid_argument If x or rate is non-finite, or rate <= 0.
 */
double exponential_pdf(double x, double rate);

/**
 * @brief Evaluate the exponential cumulative distribution function.
 *
 * Returns zero for x <= 0.
 *
 * @param x Point at which to evaluate the CDF.
 * @param rate Positive, finite rate parameter.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If x or rate is non-finite, or rate <= 0.
 */
double exponential_cdf(double x, double rate);

/**
 * @brief Calculate the theoretical moments of an exponential distribution.
 *
 * @param rate Positive, finite rate parameter.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If rate is non-finite or not positive.
 */
DistributionMoments exponential_moments(double rate);

// Gamma distribution

/**
 * @brief Evaluate the gamma probability density function.
 *
 * Returns zero for negative x. At x = 0, the density depends on the
 * shape parameter and may be zero, finite or infinite.
 *
 * @param x Point at which to evaluate the density.
 * @param shape Positive, finite shape parameter.
 * @param scale Positive, finite scale parameter.
 * @return Probability density at x.
 * @throws std::invalid_argument If an input is non-finite or either
 * parameter is not positive.
 */
double gamma_pdf(double x, double shape, double scale);

/**
 * @brief Evaluate the gamma cumulative distribution function.
 *
 * Uses the regularized lower incomplete gamma function.
 *
 * @param x Point at which to evaluate the CDF.
 * @param shape Positive, finite shape parameter.
 * @param scale Positive, finite scale parameter.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If an input is non-finite or either
 * parameter is not positive.
 * @throws std::runtime_error If the numerical gamma calculation fails
 * to converge.
 */
double gamma_cdf(double x, double shape, double scale);

/**
 * @brief Calculate the theoretical moments of a gamma distribution.
 *
 * @param shape Positive, finite shape parameter.
 * @param scale Positive, finite scale parameter.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If either parameter is non-finite or
 * not positive.
 */
DistributionMoments gamma_moments(double shape, double scale);

// Beta distribution

/**
 * @brief Evaluate the beta probability density function.
 *
 * The distribution is supported on [0, 1]. Endpoint density values
 * depend on the alpha and beta parameters and may be zero, finite or
 * infinite.
 *
 * @param x Point at which to evaluate the density.
 * @param alpha Positive, finite first shape parameter.
 * @param beta Positive, finite second shape parameter.
 * @return Probability density at x, or zero outside [0, 1].
 * @throws std::invalid_argument If an input is non-finite or either
 * parameter is not positive.
 */
double beta_pdf(double x, double alpha, double beta);

/**
 * @brief Evaluate the beta cumulative distribution function.
 *
 * Uses the regularized incomplete beta function.
 *
 * @param x Point at which to evaluate the CDF.
 * @param alpha Positive, finite first shape parameter.
 * @param beta Positive, finite second shape parameter.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If an input is non-finite or either
 * parameter is not positive.
 * @throws std::runtime_error If the numerical beta calculation fails
 * to converge.
 */
double beta_cdf(double x, double alpha, double beta);

/**
 * @brief Calculate the theoretical moments of a beta distribution.
 *
 * @param alpha Positive, finite first shape parameter.
 * @param beta Positive, finite second shape parameter.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If either parameter is non-finite or
 * not positive.
 */
DistributionMoments beta_moments(double alpha, double beta);

// Lognormal distribution

/**
 * @brief Evaluate the lognormal probability density function.
 *
 * The parameters describe the mean and standard deviation of the
 * underlying normally distributed logarithm.
 *
 * Returns zero for x <= 0.
 *
 * @param x Point at which to evaluate the density.
 * @param log_mean Mean of the underlying normal distribution.
 * Must be finite.
 * @param log_standard_deviation Positive, finite standard deviation
 * of the underlying normal distribution.
 * @return Probability density at x.
 * @throws std::invalid_argument If an input is non-finite or the
 * log standard deviation is not positive.
 */
double lognormal_pdf(double x, double log_mean, double log_standard_deviation);

/**
 * @brief Evaluate the lognormal cumulative distribution function.
 *
 * Uses the normal CDF applied to the logarithm of x. Returns zero for
 * x <= 0.
 *
 * @param x Point at which to evaluate the CDF.
 * @param log_mean Mean of the underlying normal distribution.
 * Must be finite.
 * @param log_standard_deviation Positive, finite standard deviation
 * of the underlying normal distribution.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If an input is non-finite or the
 * log standard deviation is not positive.
 */
double lognormal_cdf(double x, double log_mean, double log_standard_deviation);

/**
 * @brief Calculate the theoretical moments of a lognormal distribution.
 *
 * @param log_mean Mean of the underlying normal distribution.
 * Must be finite.
 * @param log_standard_deviation Positive, finite standard deviation
 * of the underlying normal distribution.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If the log mean is non-finite or the
 * log standard deviation is not positive.
 *
 * @note Moments may overflow for extreme parameter values.
 */
DistributionMoments lognormal_moments(double log_mean, double log_standard_deviation);

// Weibull distribution

/**
 * @brief Evaluate the Weibull probability density function.
 *
 * Returns zero for negative x. At x = 0, the density depends on the
 * shape parameter and may be zero, finite or infinite.
 *
 * @param x Point at which to evaluate the density.
 * @param shape Positive, finite shape parameter.
 * @param scale Positive, finite scale parameter.
 * @return Probability density at x.
 * @throws std::invalid_argument If an input is non-finite or either
 * parameter is not positive.
 */
double weibull_pdf(double x, double shape, double scale);

/**
 * @brief Evaluate the Weibull cumulative distribution function.
 *
 * Returns zero for x <= 0.
 *
 * @param x Point at which to evaluate the CDF.
 * @param shape Positive, finite shape parameter.
 * @param scale Positive, finite scale parameter.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If an input is non-finite or either
 * parameter is not positive.
 */
double weibull_cdf(double x, double shape, double scale);

/**
 * @brief Calculate the theoretical moments of a Weibull distribution.
 *
 * @param shape Positive, finite shape parameter.
 * @param scale Positive, finite scale parameter.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If either parameter is non-finite or
 * not positive.
 *
 * @note Extreme parameter values may cause numerical overflow or
 * undefined moment calculations.
 */
DistributionMoments weibull_moments(double shape, double scale);

// Chi-squared distribution

/**
 * @brief Evaluate the chi-squared probability density function.
 *
 * Evaluated using the equivalent gamma distribution with shape
 * degrees_of_freedom / 2 and scale 2.
 *
 * @param x Point at which to evaluate the density.
 * @param degrees_of_freedom Positive, finite degrees of freedom.
 * @return Probability density at x.
 * @throws std::invalid_argument If x or degrees_of_freedom is non-finite,
 * or degrees_of_freedom is not positive.
 */
double chi_squared_pdf(double x, double degrees_of_freedom);

/**
 * @brief Evaluate the chi-squared cumulative distribution function.
 *
 * Evaluated using the equivalent gamma distribution.
 *
 * @param x Point at which to evaluate the CDF.
 * @param degrees_of_freedom Positive, finite degrees of freedom.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If x or degrees_of_freedom is non-finite,
 * or degrees_of_freedom is not positive.
 * @throws std::runtime_error If the underlying gamma calculation
 * fails to converge.
 */
double chi_squared_cdf(double x, double degrees_of_freedom);

/**
 * @brief Calculate the theoretical moments of a chi-squared distribution.
 *
 * @param degrees_of_freedom Positive, finite degrees of freedom.
 * @return Mean, variance, skewness and excess kurtosis.
 * @throws std::invalid_argument If degrees_of_freedom is non-finite
 * or not positive.
 */
DistributionMoments chi_squared_moments(double degrees_of_freedom);

// Student's t distribution

/**
 * @brief Evaluate the Student's t probability density function.
 *
 * @param x Point at which to evaluate the density.
 * @param degrees_of_freedom Positive, finite degrees of freedom.
 * @return Probability density at x.
 * @throws std::invalid_argument If x or degrees_of_freedom is non-finite,
 * or degrees_of_freedom is not positive.
 */
double student_t_pdf(double x, double degrees_of_freedom);

/**
 * @brief Evaluate the Student's t cumulative distribution function.
 *
 * Uses the regularized incomplete beta function.
 *
 * @param x Point at which to evaluate the CDF.
 * @param degrees_of_freedom Positive, finite degrees of freedom.
 * @return Cumulative probability P(X <= x).
 * @throws std::invalid_argument If x or degrees_of_freedom is non-finite,
 * or degrees_of_freedom is not positive.
 * @throws std::runtime_error If the numerical beta calculation
 * fails to converge.
 */
double student_t_cdf(double x, double degrees_of_freedom);

/**
 * @brief Calculate the theoretical moments of a Student's t distribution.
 *
 * The existence of the moments depends on the degrees of freedom.
 * Undefined moments are represented using NaN, while an infinite
 * variance is represented using infinity.
 *
 * @param degrees_of_freedom Positive, finite degrees of freedom.
 * @return Mean, variance, skewness and excess kurtosis. The mean is
 * defined only for degrees of freedom greater than 1; variance is
 * finite only above 2; skewness is defined above 3; excess kurtosis
 * is defined above 4.
 * @throws std::invalid_argument If degrees_of_freedom is non-finite
 * or not positive.
 */
DistributionMoments student_t_moments(double degrees_of_freedom);

// Binomial distribution

/**
 * @brief Evaluate the binomial probability mass function.
 *
 * Calculates the probability of observing exactly `successes`
 * successes in `trials` independent Bernoulli trials.
 *
 * @param successes Number of successes being evaluated.
 * @param trials Total number of trials.
 * @param probability Success probability for each trial, in [0, 1].
 * @return Probability of exactly `successes` successes. Returns zero
 * if successes exceeds trials.
 * @throws std::invalid_argument If probability is non-finite or outside
 * [0, 1].
 */
double binomial_pmf(unsigned int successes, unsigned int trials, double probability);

/**
 * @brief Evaluate the binomial cumulative distribution function.
 *
 * Returns the probability of observing at most `successes` successes.
 *
 * @param successes Upper number of successes included in the CDF.
 * @param trials Total number of trials.
 * @param probability Success probability for each trial, in [0, 1].
 * @return Cumulative probability P(X <= successes).
 * @throws std::invalid_argument If probability is non-finite or outside
 * [0, 1].
 * @throws std::runtime_error If the numerical beta calculation
 * fails to converge.
 */
double binomial_cdf(unsigned int successes, unsigned int trials, double probability);

/**
 * @brief Calculate the theoretical moments of a binomial distribution.
 *
 * @param trials Number of independent Bernoulli trials.
 * @param probability Success probability for each trial, in [0, 1].
 * @return Mean, variance, skewness and excess kurtosis. Skewness and
 * excess kurtosis are NaN when the variance is zero.
 * @throws std::invalid_argument If probability is non-finite or outside
 * [0, 1].
 */
DistributionMoments binomial_moments(unsigned int trials, double probability);

// Poisson distribution

/**
 * @brief Evaluate the Poisson probability mass function.
 *
 * Calculates the probability of observing exactly `events` events
 * for the supplied rate parameter.
 *
 * @param events Number of events.
 * @param rate Finite, non-negative Poisson rate parameter.
 * @return Probability of exactly `events` events.
 * @throws std::invalid_argument If rate is non-finite or negative.
 */
double poisson_pmf(unsigned int events, double rate);

/**
 * @brief Evaluate the Poisson cumulative distribution function.
 *
 * Returns the probability of observing at most `events` events.
 *
 * @param events Upper number of events included in the CDF.
 * @param rate Finite, non-negative Poisson rate parameter.
 * @return Cumulative probability P(X <= events).
 * @throws std::invalid_argument If rate is non-finite or negative.
 * @throws std::runtime_error If the numerical gamma calculation
 * fails to converge.
 */
double poisson_cdf(unsigned int events, double rate);

/**
 * @brief Calculate the theoretical moments of a Poisson distribution.
 *
 * @param rate Finite, non-negative Poisson rate parameter.
 * @return Mean, variance, skewness and excess kurtosis. At rate zero,
 * skewness and excess kurtosis are represented as NaN.
 * @throws std::invalid_argument If rate is non-finite or negative.
 */
DistributionMoments poisson_moments(double rate);

}