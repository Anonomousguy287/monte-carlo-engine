#pragma once

/**
 * @file estimators.hpp
 * @brief Monte Carlo estimators and summary calculations.
 *
 * Includes integration, expected-value and event-probability estimates,
 * descriptive statistics, confidence intervals, and sequential estimation.
 */

#include "montecarlo/random.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace montecarlo {

/// Lower and upper bounds of a confidence interval.
struct ConfidenceInterval {
    double lower;
    double upper;
};

/// Result and stopping information from sequential estimation.
struct SequentialEstimate {
    double estimate;
    double standard_error;
    ConfidenceInterval confidence_interval;
    std::size_t samples_used;
    bool converged;
};

// Basic Monte Carlo estimates and numerical integration.
double estimate_mean(const std::vector<double>& values);
double estimate_pi(std::size_t samples, std::uint64_t seed);

double estimate_integral(
    const std::function<double(double)>& function,
    double lower,
    double upper,
    std::size_t samples,
    std::uint64_t seed
);

double estimate_multidimensional_integral(
    const std::function<double(const std::vector<double>&)>& function,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    std::size_t samples,
    std::uint64_t seed
);

// Estimates and uncertainty summaries calculated from observed values.
double estimate_expected_value(const std::vector<double>& sampled_values);
double estimate_probability_of_event(const std::vector<bool>& outcomes);

double estimate_sample_variance(const std::vector<double>& values);
double estimate_standard_deviation(const std::vector<double>& values);
double estimate_standard_error(const std::vector<double>& values);
ConfidenceInterval estimate_confidence_interval(
    const std::vector<double>& values,
    double z_score
);

// Relationships, weighted summaries, quantiles, and batch means.
double estimate_covariance(
    const std::vector<double>& first,
    const std::vector<double>& second
);
double estimate_correlation(
    const std::vector<double>& first,
    const std::vector<double>& second
);
double estimate_weighted_mean(
    const std::vector<double>& values,
    const std::vector<double>& weights
);
double estimate_quantile(const std::vector<double>& values, double probability);
double estimate_median(const std::vector<double>& values);
std::vector<double> estimate_batch_means(
    const std::vector<double>& values,
    std::size_t batch_size
);

/// Sample in batches until the target interval half-width is reached or
/// maximum_samples is exhausted.
SequentialEstimate estimate_sequentially(
    const std::function<double(RandomNumberGenerator&)>& sampler,
    double target_half_width,
    double z_score,
    std::size_t batch_size,
    std::size_t maximum_samples,
    std::uint64_t seed
);

}