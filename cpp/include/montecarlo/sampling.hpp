#pragma once

/**
 * @file sampling.hpp
 * @brief Random sampling routines for common and user-defined distributions.
 *
 * Includes continuous and discrete sampling, inverse-transform and rejection
 * sampling, sampling without replacement, weighted and stratified sampling,
 * and multivariate normal sampling. Overloads accepting a generator continue
 * its current random stream; seed-based overloads initialise their own stream.
 */

#include "montecarlo/random.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace montecarlo {

// Uniform sampling over [lower, upper].

std::vector<double> uniform_samples(
    std::size_t count,
    double lower,
    double upper,
    RandomNumberGenerator& generator
);

std::vector<double> uniform_samples(
    std::size_t count,
    double lower,
    double upper,
    std::uint64_t seed
);

// Normal sampling using the Box-Muller transform.

std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    RandomNumberGenerator& generator
);

std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed
);

// Exponential sampling parameterised by its rate.

std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    RandomNumberGenerator& generator
);

std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
);

// Discrete binomial and Poisson sampling.

std::vector<std::uint64_t> binomial_samples(
    std::size_t count,
    std::uint64_t trials,
    double probability,
    std::uint64_t seed
);

std::vector<std::uint64_t> poisson_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
);

// Generic inverse transform sampling.
// The supplied function maps a uniform probability in [0, 1)
// to a sample value using the distribution's inverse CDF.

double inverse_transform_sample(
    RandomNumberGenerator& generator,
    const std::function<double(double)>& inverse_cdf
);

std::vector<double> inverse_transform_samples(
    std::size_t count,
    const std::function<double(double)>& inverse_cdf,
    std::uint64_t seed
);

// Sampling without replacement

/// Select distinct elements from population without replacement.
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

// Generic batch sampling.
// The sampler is called once for every requested sample.

/// Invoke sampler count times and collect the returned values.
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

// Multidimensional uniform sampling.
// Returns count points, each containing dimensions coordinates.

std::vector<std::vector<double>> multidimensional_uniform_samples(
    std::size_t count,
    std::size_t dimensions,
    double lower,
    double upper,
    RandomNumberGenerator& generator
);

std::vector<std::vector<double>> multidimensional_uniform_samples(
    std::size_t count,
    std::size_t dimensions,
    double lower,
    double upper,
    std::uint64_t seed
);

// Rejection sampling.
// density must be non-negative and no greater than max_density
// throughout the requested interval.

/// Generate samples by rejection using density as the acceptance function.
std::vector<double> rejection_samples(
    std::size_t count,
    double lower,
    double upper,
    double max_density,
    const std::function<double(double)>& density,
    std::uint64_t seed
);

// Weighted sampling with replacement.
// Each weight must be finite and non-negative.
// At least one weight must be positive.

/// Draw indices with replacement in proportion to their weights.
std::vector<std::size_t> weighted_sample_indices(
    const std::vector<double>& weights,
    std::size_t sample_size,
    RandomNumberGenerator& generator
);

std::vector<std::size_t> weighted_sample_indices(
    const std::vector<double>& weights,
    std::size_t sample_size,
    std::uint64_t seed
);

// Stratified sampling.
// Produces one sample from each equally sized probability stratum.

std::vector<double> stratified_samples(
    std::size_t count,
    double lower,
    double upper,
    RandomNumberGenerator& generator
);

std::vector<double> stratified_samples(
    std::size_t count,
    double lower,
    double upper,
    std::uint64_t seed
);

// Multivariate normal sampling.
// The covariance matrix must be symmetric and positive-definite.

/// Draw vectors from a multivariate normal distribution.
/// The covariance matrix must match mean dimensions and be positive-definite.
std::vector<std::vector<double>> multivariate_normal_samples(
    std::size_t count,
    const std::vector<double>& mean,
    const std::vector<std::vector<double>>& covariance,
    std::uint64_t seed
);

}