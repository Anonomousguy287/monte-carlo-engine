/**
 * @file sampling.cpp
 * @brief Sampling routines for common distributions and multidimensional random variables.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace montecarlo {

namespace {

constexpr double TWO_PI = 6.283185307179586476925286766559;

void validate_interval(double lower, double upper) {
    if (!std::isfinite(lower) || !std::isfinite(upper)) {
        throw std::invalid_argument(
            "Sampling bounds must be finite."
        );
    }

    if (lower > upper) {
        throw std::invalid_argument(
            "Lower sampling bound cannot exceed upper bound."
        );
    }

    if (!std::isfinite(upper - lower)) {
        throw std::invalid_argument(
            "Sampling interval width must be finite."
        );
    }
}

void validate_normal_parameters(
    double mean,
    double standard_deviation
) {
    if (!std::isfinite(mean)) {
        throw std::invalid_argument(
            "Normal distribution mean must be finite."
        );
    }

    if (!std::isfinite(standard_deviation) ||
        standard_deviation < 0.0) {
        throw std::invalid_argument(
            "Normal standard deviation must be finite and non-negative."
        );
    }
}

void validate_exponential_rate(double rate) {
    if (!std::isfinite(rate) || rate <= 0.0) {
        throw std::invalid_argument(
            "Exponential rate must be finite and greater than zero."
        );
    }
}

double checked_normal_value(
    double mean,
    double standard_deviation,
    double standard_normal
) {
    const double value = mean + standard_deviation * standard_normal;

    if (!std::isfinite(value)) {
        throw std::overflow_error(
            "Normal sample exceeded the representable numeric range."
        );
    }

    return value;
}

std::vector<std::vector<double>> cholesky_decomposition(
    const std::vector<std::vector<double>>& matrix
) {
    const std::size_t dimensions = matrix.size();

    std::vector<std::vector<double>> lower(
        dimensions,
        std::vector<double>(dimensions, 0.0)
    );

    for (std::size_t i = 0; i < dimensions; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            long double sum = matrix[i][j];

            for (std::size_t k = 0; k < j; ++k) {
                sum -= static_cast<long double>(lower[i][k])
                    * lower[j][k];
            }

            if (i == j) {
                if (!(sum > 0.0L) || !std::isfinite(sum)) {
                    throw std::invalid_argument(
                        "Covariance matrix must be positive-definite."
                    );
                }

                lower[i][j] = std::sqrt(static_cast<double>(sum));
            } else {
                lower[i][j] = static_cast<double>(
                    sum / lower[j][j]
                );

                if (!std::isfinite(lower[i][j])) {
                    throw std::invalid_argument(
                        "Covariance matrix decomposition failed."
                    );
                }
            }
        }
    }

    return lower;
}

}

std::vector<double> uniform_samples(
    std::size_t count,
    double lower,
    double upper,
    RandomNumberGenerator& generator
) {
    validate_interval(lower, upper);

    std::vector<double> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        values.push_back(generator.uniform(lower, upper));
    }

    return values;
}

std::vector<double> uniform_samples(
    std::size_t count,
    double lower,
    double upper,
    std::uint64_t seed
) {
    RandomNumberGenerator generator(seed);

    return uniform_samples(count, lower, upper, generator);
}

std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    RandomNumberGenerator& generator
) {
    validate_normal_parameters(mean, standard_deviation);

    if (standard_deviation == 0.0) {
        return std::vector<double>(count, mean);
    }

    std::vector<double> values;
    values.reserve(count);

    while (values.size() < count) {
        double u1 = generator.uniform();
        const double u2 = generator.uniform();

        // Box-Muller requires u1 to be strictly greater than zero.
        u1 = std::max(
            u1,
            std::numeric_limits<double>::min()
        );

        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = TWO_PI * u2;

        const double z1 = radius * std::cos(angle);
        const double z2 = radius * std::sin(angle);

        values.push_back(
            checked_normal_value(mean, standard_deviation, z1)
        );

        if (values.size() < count) {
            values.push_back(
                checked_normal_value(mean, standard_deviation, z2)
            );
        }
    }

    return values;
}

std::vector<double> normal_samples(
    std::size_t count,
    double mean,
    double standard_deviation,
    std::uint64_t seed
) {
    RandomNumberGenerator generator(seed);

    return normal_samples(
        count,
        mean,
        standard_deviation,
        generator
    );
}

std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    RandomNumberGenerator& generator
) {
    validate_exponential_rate(rate);

    std::vector<double> values;
    values.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        const double u = generator.uniform();

        const double value = -std::log1p(-u) / rate;

        if (!std::isfinite(value)) {
            throw std::overflow_error(
                "Exponential sample exceeded the representable numeric range."
            );
        }

        values.push_back(value);
    }

    return values;
}

std::vector<double> exponential_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
) {
    RandomNumberGenerator generator(seed);

    return exponential_samples(count, rate, generator);
}

std::vector<std::uint64_t> binomial_samples(
    std::size_t count,
    std::uint64_t trials,
    double probability,
    std::uint64_t seed
) {
    if (!std::isfinite(probability) ||
        probability < 0.0 ||
        probability > 1.0) {
        throw std::invalid_argument(
            "Binomial probability must be between zero and one."
        );
    }

    RandomNumberGenerator generator(seed);

    std::binomial_distribution<std::uint64_t> distribution(
        trials,
        probability
    );

    return batch_samples(count, [&]() {
        return distribution(generator);
    });
}

std::vector<std::uint64_t> poisson_samples(
    std::size_t count,
    double rate,
    std::uint64_t seed
) {
    if (!std::isfinite(rate) || rate < 0.0) {
        throw std::invalid_argument(
            "Poisson rate must be finite and non-negative."
        );
    }

    if (rate == 0.0) {
        return std::vector<std::uint64_t>(count, 0);
    }

    RandomNumberGenerator generator(seed);

    std::poisson_distribution<std::uint64_t> distribution(rate);

    return batch_samples(count, [&]() {
        return distribution(generator);
    });
}

double inverse_transform_sample(
    RandomNumberGenerator& generator,
    const std::function<double(double)>& inverse_cdf
) {
    if (!inverse_cdf) {
        throw std::invalid_argument(
            "Inverse CDF function cannot be empty."
        );
    }

    const double probability = std::clamp(
        generator.uniform(),
        std::nextafter(0.0, 1.0),
        std::nextafter(1.0, 0.0)
    );

    const double value = inverse_cdf(probability);

    if (!std::isfinite(value)) {
        throw std::runtime_error(
            "Inverse CDF returned a non-finite sample."
        );
    }

    return value;
}

std::vector<double> inverse_transform_samples(
    std::size_t count,
    const std::function<double(double)>& inverse_cdf,
    std::uint64_t seed
) {
    if (!inverse_cdf) {
        throw std::invalid_argument(
            "Inverse CDF function cannot be empty."
        );
    }

    RandomNumberGenerator generator(seed);

    return batch_samples(count, [&]() {
        return inverse_transform_sample(generator, inverse_cdf);
    });
}

std::vector<std::vector<double>> multidimensional_uniform_samples(
    std::size_t count,
    std::size_t dimensions,
    double lower,
    double upper,
    RandomNumberGenerator& generator
) {
    validate_interval(lower, upper);

    if (dimensions == 0 && count > 0) {
        throw std::invalid_argument(
            "Number of dimensions must be greater than zero."
        );
    }

    std::vector<std::vector<double>> samples;
    samples.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        samples.push_back(
            uniform_samples(dimensions, lower, upper, generator)
        );
    }

    return samples;
}

std::vector<std::vector<double>> multidimensional_uniform_samples(
    std::size_t count,
    std::size_t dimensions,
    double lower,
    double upper,
    std::uint64_t seed
) {
    RandomNumberGenerator generator(seed);

    return multidimensional_uniform_samples(
        count,
        dimensions,
        lower,
        upper,
        generator
    );
}

std::vector<double> rejection_samples(
    std::size_t count,
    double lower,
    double upper,
    double max_density,
    const std::function<double(double)>& density,
    std::uint64_t seed
) {
    validate_interval(lower, upper);

    if (!std::isfinite(max_density) || max_density <= 0.0) {
        throw std::invalid_argument(
            "Maximum density must be finite and greater than zero."
        );
    }

    if (!density) {
        throw std::invalid_argument(
            "Density function cannot be empty."
        );
    }

    RandomNumberGenerator generator(seed);

    std::vector<double> samples;
    samples.reserve(count);

    // This limit prevents an invalid envelope from causing an endless loop.
    const std::size_t max_attempts =
        count > (std::numeric_limits<std::size_t>::max() - 1000) / 1000
            ? std::numeric_limits<std::size_t>::max()
            : count * 1000 + 1000;

    std::size_t attempts = 0;

    while (samples.size() < count && attempts < max_attempts) {
        ++attempts;

        const double candidate = generator.uniform(lower, upper);
        const double candidate_density = density(candidate);

        if (!std::isfinite(candidate_density) || candidate_density < 0.0) {
            throw std::invalid_argument(
                "Density must return finite, non-negative values."
            );
        }

        if (candidate_density > max_density) {
            throw std::invalid_argument(
                "Maximum density does not bound the supplied density."
            );
        }

        const double threshold =
            generator.uniform() * max_density;

        if (threshold <= candidate_density) {
            samples.push_back(candidate);
        }
    }

    if (samples.size() != count) {
        throw std::runtime_error(
            "Rejection sampling exceeded its maximum attempt count."
        );
    }

    return samples;
}

std::vector<std::size_t> weighted_sample_indices(
    const std::vector<double>& weights,
    std::size_t sample_size,
    RandomNumberGenerator& generator
) {
    if (weights.empty() && sample_size > 0) {
        throw std::invalid_argument(
            "Weights cannot be empty when samples are requested."
        );
    }

    long double total_weight = 0.0L;

    for (double weight : weights) {
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument(
                "Weights must be finite and non-negative."
            );
        }

        total_weight += weight;
    }

    if (sample_size == 0) {
        return {};
    }

    if (!(total_weight > 0.0L) || !std::isfinite(total_weight)) {
        throw std::invalid_argument(
            "At least one weight must be positive."
        );
    }

    std::discrete_distribution<std::size_t> distribution(
        weights.begin(),
        weights.end()
    );

    std::vector<std::size_t> indices;
    indices.reserve(sample_size);

    for (std::size_t i = 0; i < sample_size; ++i) {
        indices.push_back(distribution(generator));
    }

    return indices;
}

std::vector<std::size_t> weighted_sample_indices(
    const std::vector<double>& weights,
    std::size_t sample_size,
    std::uint64_t seed
) {
    RandomNumberGenerator generator(seed);

    return weighted_sample_indices(weights, sample_size, generator);
}

std::vector<double> stratified_samples(
    std::size_t count,
    double lower,
    double upper,
    RandomNumberGenerator& generator
) {
    validate_interval(lower, upper);

    if (count == 0) {
        return {};
    }

    std::vector<double> samples;
    samples.reserve(count);

    const double width = (upper - lower) / static_cast<double>(count);

    for (std::size_t i = 0; i < count; ++i) {
        const double stratum_lower =
            lower + static_cast<double>(i) * width;

        const double stratum_upper =
            i + 1 == count
                ? upper
                : lower + static_cast<double>(i + 1) * width;

        samples.push_back(
            generator.uniform(stratum_lower, stratum_upper)
        );
    }

    return samples;
}

std::vector<double> stratified_samples(
    std::size_t count,
    double lower,
    double upper,
    std::uint64_t seed
) {
    RandomNumberGenerator generator(seed);

    return stratified_samples(count, lower, upper, generator);
}

std::vector<std::vector<double>> multivariate_normal_samples(
    std::size_t count,
    const std::vector<double>& mean,
    const std::vector<std::vector<double>>& covariance,
    std::uint64_t seed
) {
    const std::size_t dimensions = mean.size();

    if (dimensions == 0) {
        throw std::invalid_argument(
            "Mean vector cannot be empty."
        );
    }

    if (covariance.size() != dimensions) {
        throw std::invalid_argument(
            "Covariance matrix dimensions must match the mean vector."
        );
    }

    for (std::size_t i = 0; i < dimensions; ++i) {
        if (!std::isfinite(mean[i])) {
            throw std::invalid_argument(
                "Mean values must be finite."
            );
        }

        if (covariance[i].size() != dimensions) {
            throw std::invalid_argument(
                "Covariance matrix must be square."
            );
        }
    }

    for (std::size_t i = 0; i < dimensions; ++i) {
        for (std::size_t j = 0; j < dimensions; ++j) {
            if (!std::isfinite(covariance[i][j])) {
                throw std::invalid_argument(
                    "Covariance values must be finite."
                );
            }

            const double scale = std::max({
                1.0,
                std::abs(covariance[i][j]),
                std::abs(covariance[j][i])
            });

            if (std::abs(covariance[i][j] - covariance[j][i])
                > 1e-10 * scale) {
                throw std::invalid_argument(
                    "Covariance matrix must be symmetric."
                );
            }
        }
    }

    const auto lower = cholesky_decomposition(covariance);

    RandomNumberGenerator generator(seed);

    std::vector<std::vector<double>> samples;
    samples.reserve(count);

    for (std::size_t sample = 0; sample < count; ++sample) {
        const auto independent = normal_samples(
            dimensions,
            0.0,
            1.0,
            generator
        );

        std::vector<double> result(dimensions, 0.0);

        for (std::size_t i = 0; i < dimensions; ++i) {
            long double value = mean[i];

            for (std::size_t j = 0; j <= i; ++j) {
                value += static_cast<long double>(lower[i][j])
                    * independent[j];
            }

            result[i] = static_cast<double>(value);

            if (!std::isfinite(result[i])) {
                throw std::overflow_error(
                    "Multivariate normal sample exceeded the numeric range."
                );
            }
        }

        samples.push_back(std::move(result));
    }

    return samples;
}

}