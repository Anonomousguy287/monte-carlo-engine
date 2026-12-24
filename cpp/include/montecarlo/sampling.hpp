#pragma once

/**
 * @file sampling.hpp
 * @brief Random sampling routines for common and user-defined distributions.
 *
 * Provides continuous and discrete sampling, inverse-transform and rejection
 * sampling, sampling without replacement, weighted and stratified sampling,
 * and multivariate normal sampling.
 *
 * Overloads accepting a RandomNumberGenerator continue its current random
 * stream. Seed-based overloads initialise a generator using the supplied seed.
 */

#include "montecarlo/random.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace montecarlo {

/**
 * @brief Generates uniform real samples within specified bounds.
 *
 * Uses the supplied generator, continuing its current random stream.
 *
 * @param count Number of samples to generate.
 * @param lower Inclusive lower bound.
 * @param upper Upper bound.
 * @param generator Random-number generator to use.
 * @return Vector of uniform samples.
 * @throws std::invalid_argument If the bounds are non-finite, reversed,
 * or the interval width is non-finite.
 */
std::vector<double> uniform_samples(
    std::size_t count,
    double lower,
    double upper,
    RandomNumberGenerator& generator
);

/**
 * @brief Generates uniform real samples using a specified seed.
 *
 * @param count Number of samples to generate.
 * @param lower Inclusive lower bound.
 * @param upper Upper bound.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of uniform samples.
 * @throws std::invalid_argument If the bounds are non-finite, reversed,
 * or the interval width is non-finite.
 */
std::vector<double> uniform_samples(
    std::size_t count,
    double lower,
    double upper,
    std::uint64_t seed
);

/**
 * @brief Generates normally distributed random samples.
 *
 * Uses the Box-Muller transform to generate standard normal values before
 * applying the requested mean and standard deviation.
 *
 * @param count Number of samples to generate.
 * @param mean Distribution mean.
 * @param standard_deviation Distribution standard deviation.
 * @param generator Random-number generator to use.
 * @return Vector of normally distributed samples.
 * @throws std::invalid_argument If the mean is non-finite or the standard
 * deviation is non-finite or negative.
 * @throws std::overflow_error If a generated sample is outside the
 * representable numeric range.
 */
std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    RandomNumberGenerator& generator
);

/**
 * @brief Generates normally distributed random samples using a seed.
 *
 * @param count Number of samples to generate.
 * @param mean Distribution mean.
 * @param standard_deviation Distribution standard deviation.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of normally distributed samples.
 * @throws std::invalid_argument If the mean is non-finite or the standard
 * deviation is non-finite or negative.
 * @throws std::overflow_error If a generated sample is outside the
 * representable numeric range.
 */
std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed
);

/**
 * @brief Generates exponentially distributed random samples.
 *
 * The distribution is parameterised by its rate, so its mean is 1 / rate.
 *
 * @param count Number of samples to generate.
 * @param rate Positive exponential rate parameter.
 * @param generator Random-number generator to use.
 * @return Vector of exponentially distributed samples.
 * @throws std::invalid_argument If the rate is non-finite or not positive.
 * @throws std::overflow_error If a generated sample is outside the
 * representable numeric range.
 */
std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    RandomNumberGenerator& generator
);

/**
 * @brief Generates exponentially distributed samples using a seed.
 *
 * @param count Number of samples to generate.
 * @param rate Positive exponential rate parameter.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of exponentially distributed samples.
 * @throws std::invalid_argument If the rate is non-finite or not positive.
 * @throws std::overflow_error If a generated sample is outside the
 * representable numeric range.
 */
std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
);

/**
 * @brief Generates samples from a binomial distribution.
 *
 * Uses the standard-library binomial distribution.
 *
 * @param count Number of samples to generate.
 * @param trials Number of Bernoulli trials per sample.
 * @param probability Success probability for each trial, in [0, 1].
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of binomial samples.
 * @throws std::invalid_argument If probability is non-finite or outside
 * the interval [0, 1].
 */
std::vector<std::uint64_t> binomial_samples(
    std::size_t count,
    std::uint64_t trials,
    double probability,
    std::uint64_t seed
);

/**
 * @brief Generates samples from a Poisson distribution.
 *
 * A zero rate produces a vector containing only zeros.
 *
 * @param count Number of samples to generate.
 * @param rate Non-negative Poisson rate parameter.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of Poisson samples.
 * @throws std::invalid_argument If the rate is non-finite or negative.
 */
std::vector<std::uint64_t> poisson_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
);

/**
 * @brief Generates one sample using inverse-transform sampling.
 *
 * Draws a uniform probability and passes it to the supplied inverse CDF.
 * The probability is kept strictly inside (0, 1) to avoid evaluating the
 * inverse CDF at either endpoint.
 *
 * @param generator Random-number generator to use.
 * @param inverse_cdf Function mapping a probability to a sample value.
 * @return Sample returned by the inverse CDF.
 * @throws std::invalid_argument If the inverse CDF function is empty.
 * @throws std::runtime_error If the inverse CDF returns a non-finite value.
 */
double inverse_transform_sample(
    RandomNumberGenerator& generator,
    const std::function<double(double)>& inverse_cdf
);

/**
 * @brief Generates multiple samples using inverse-transform sampling.
 *
 * @param count Number of samples to generate.
 * @param inverse_cdf Function mapping probabilities to sample values.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of generated samples.
 * @throws std::invalid_argument If the inverse CDF function is empty.
 * @throws std::runtime_error If the inverse CDF returns a non-finite value.
 */
std::vector<double> inverse_transform_samples(
    std::size_t count,
    const std::function<double(double)>& inverse_cdf,
    std::uint64_t seed
);

/**
 * @brief Samples distinct elements from a population without replacement.
 *
 * The selected elements are returned in the order produced by the
 * underlying index sampler.
 *
 * @tparam T Population element type.
 * @param population Source population.
 * @param sample_size Number of elements to select.
 * @param generator Random-number generator to use.
 * @return Vector containing the selected elements.
 * @throws std::invalid_argument If sample_size exceeds the population size.
 */
template <typename T>
std::vector<T> sample_without_replacement(
    const std::vector<T>& population,
    std::size_t sample_size,
    RandomNumberGenerator& generator
) {
    const auto indices = generator.sample_indices(
        population.size(),
        sample_size
    );

    std::vector<T> result;
    result.reserve(sample_size);

    for (const std::size_t index : indices) {
        result.push_back(population[index]);
    }

    return result;
}

/**
 * @brief Invokes a sampler repeatedly and collects its results.
 *
 * @tparam Sampler Callable type whose result is used as the vector element
 * type.
 * @param count Number of times to invoke the sampler.
 * @param sampler Callable object invoked once per sample.
 * @return Vector containing the sampler results.
 */
template <typename Sampler>
auto batch_samples(
    std::size_t count,
    Sampler sampler
) -> std::vector<std::invoke_result_t<Sampler&>> {
    using Result = std::invoke_result_t<Sampler&>;

    std::vector<Result> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(sampler());
    }

    return values;
}

/**
 * @brief Generates uniform samples in a multidimensional space.
 *
 * Each output element is a point containing the requested number of
 * independently sampled coordinates.
 *
 * @param count Number of points to generate.
 * @param dimensions Number of coordinates per point.
 * @param lower Inclusive lower bound for each coordinate.
 * @param upper Upper bound for each coordinate.
 * @param generator Random-number generator to use.
 * @return Vector of points, each represented by a vector of coordinates.
 * @throws std::invalid_argument If the bounds are invalid or dimensions
 * is zero while count is positive.
 */
std::vector<std::vector<double>> multidimensional_uniform_samples(
    std::size_t count,
    std::size_t dimensions,
    double lower,
    double upper,
    RandomNumberGenerator& generator
);

/**
 * @brief Generates multidimensional uniform samples using a seed.
 *
 * @param count Number of points to generate.
 * @param dimensions Number of coordinates per point.
 * @param lower Inclusive lower bound for each coordinate.
 * @param upper Upper bound for each coordinate.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of points, each represented by a vector of coordinates.
 * @throws std::invalid_argument If the bounds are invalid or dimensions
 * is zero while count is positive.
 */
std::vector<std::vector<double>> multidimensional_uniform_samples(
    std::size_t count,
    std::size_t dimensions,
    double lower,
    double upper,
    std::uint64_t seed
);

/**
 * @brief Generates samples using rejection sampling.
 *
 * Proposes candidates uniformly over the requested interval and accepts
 * each candidate according to its density relative to max_density.
 * The supplied maximum must bound the density throughout the interval.
 *
 * @param count Number of accepted samples to generate.
 * @param lower Inclusive lower bound of the sampling interval.
 * @param upper Upper bound of the sampling interval.
 * @param max_density Positive upper bound on the density.
 * @param density Non-negative density function.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of accepted samples.
 * @throws std::invalid_argument If the interval or maximum density is
 * invalid, the density function is empty, the density returns a negative
 * or non-finite value, or the density exceeds max_density.
 * @throws std::runtime_error If the maximum number of attempts is reached
 * before enough samples are accepted.
 */
std::vector<double> rejection_samples(
    std::size_t count,
    double lower,
    double upper,
    double max_density,
    const std::function<double(double)>& density,
    std::uint64_t seed
);

/**
 * @brief Draws indices with replacement in proportion to their weights.
 *
 * Each selected index is sampled independently according to the relative
 * weights. An index may therefore be selected more than once.
 *
 * @param weights Non-negative weights associated with the population.
 * @param sample_size Number of indices to draw.
 * @param generator Random-number generator to use.
 * @return Vector of sampled indices.
 * @throws std::invalid_argument If samples are requested from an empty
 * weight vector, any weight is negative or non-finite, or no positive
 * total weight is available.
 */
std::vector<std::size_t> weighted_sample_indices(
    const std::vector<double>& weights,
    std::size_t sample_size,
    RandomNumberGenerator& generator
);

/**
 * @brief Draws weighted indices with replacement using a seed.
 *
 * @param weights Non-negative weights associated with the population.
 * @param sample_size Number of indices to draw.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of sampled indices.
 * @throws std::invalid_argument If samples are requested from an empty
 * weight vector, any weight is negative or non-finite, or no positive
 * total weight is available.
 */
std::vector<std::size_t> weighted_sample_indices(
    const std::vector<double>& weights,
    std::size_t sample_size,
    std::uint64_t seed
);

/**
 * @brief Generates stratified uniform samples over an interval.
 *
 * Divides the interval into count equally sized strata and draws one
 * sample from each stratum.
 *
 * @param count Number of strata and samples.
 * @param lower Inclusive lower bound.
 * @param upper Upper bound.
 * @param generator Random-number generator to use.
 * @return Vector containing one sample from each stratum.
 * @throws std::invalid_argument If the interval bounds or width are invalid.
 */
std::vector<double> stratified_samples(
    std::size_t count,
    double lower,
    double upper,
    RandomNumberGenerator& generator
);

/**
 * @brief Generates stratified uniform samples using a seed.
 *
 * @param count Number of strata and samples.
 * @param lower Inclusive lower bound.
 * @param upper Upper bound.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector containing one sample from each stratum.
 * @throws std::invalid_argument If the interval bounds or width are invalid.
 */
std::vector<double> stratified_samples(
    std::size_t count,
    double lower,
    double upper,
    std::uint64_t seed
);

/**
 * @brief Generates samples from a multivariate normal distribution.
 *
 * Uses a Cholesky decomposition of the covariance matrix to transform
 * independent standard normal samples into correlated samples.
 *
 * @param count Number of samples to generate.
 * @param mean Mean vector.
 * @param covariance Symmetric positive-definite covariance matrix.
 * @param seed Seed used to initialise the random-number generator.
 * @return Vector of samples, each represented by a vector of coordinates.
 * @throws std::invalid_argument If the mean is empty or non-finite, the
 * covariance dimensions do not match, the covariance matrix is not square
 * or symmetric, or it is not positive-definite.
 * @throws std::overflow_error If a generated sample exceeds the
 * representable numeric range.
 */
std::vector<std::vector<double>> multivariate_normal_samples(
    std::size_t count,
    const std::vector<double>& mean,
    const std::vector<std::vector<double>>& covariance,
    std::uint64_t seed
);

}

