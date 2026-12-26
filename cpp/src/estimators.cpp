/**
 * @file estimators.cpp
 * @brief Monte Carlo estimators for means, probabilities, constants, and definite integrals.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/estimators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace montecarlo {
namespace {

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

void require_nonempty(const std::vector<double>& values, const char* name) {
    if (values.empty()) {
        throw std::invalid_argument(std::string(name) + " must not be empty");
    }
}

void require_finite_values(const std::vector<double>& values, const char* name) {
    require_nonempty(values, name);
    for (double value : values) {
        require_finite(value, name);
    }
}

void require_matching_sizes(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    if (first.size() != second.size()) {
        throw std::invalid_argument("input vectors must have the same size");
    }
    if (first.empty()) {
        throw std::invalid_argument("input vectors must not be empty");
    }
}

long double compensated_sum(const std::vector<double>& values) {
    long double sum = 0.0L;
    long double compensation = 0.0L;
    for (double value : values) {
        const long double adjusted = static_cast<long double>(value) - compensation;
        const long double next = sum + adjusted;
        compensation = (next - sum) - adjusted;
        sum = next;
    }
    return sum;
}

struct RunningStatistics {
    std::size_t count = 0;
    long double mean = 0.0L;
    long double sum_squared_deviations = 0.0L;

    void add(double value) {
        ++count;
        const long double x = static_cast<long double>(value);
        const long double delta = x - mean;
        mean += delta / static_cast<long double>(count);
        const long double delta_after = x - mean;
        sum_squared_deviations += delta * delta_after;
    }

    double sample_variance() const {
        if (count < 2) {
            throw std::invalid_argument("at least two observations are required");
        }
        const long double result =
            sum_squared_deviations / static_cast<long double>(count - 1);
        const double converted = static_cast<double>(result);
        if (!std::isfinite(converted)) {
            throw std::overflow_error("variance is outside the representable double range");
        }
        return std::max(0.0, converted);
    }

    double mean_as_double() const {
        const double result = static_cast<double>(mean);
        if (!std::isfinite(result)) {
            throw std::overflow_error("mean is outside the representable double range");
        }
        return result;
    }
};

void validate_integral_inputs(
    double lower,
    double upper,
    std::size_t samples
) {
    require_finite(lower, "lower");
    require_finite(upper, "upper");
    if (!(lower < upper)) {
        throw std::invalid_argument("lower must be less than upper");
    }
    if (samples == 0) {
        throw std::invalid_argument("samples must be greater than zero");
    }
    if (!std::isfinite(upper - lower)) {
        throw std::invalid_argument("integration interval width must be finite");
    }
}

}

double estimate_mean(const std::vector<double>& values) {
    require_finite_values(values, "values");
    const long double mean = compensated_sum(values) /
                             static_cast<long double>(values.size());
    const double result = static_cast<double>(mean);
    if (!std::isfinite(result)) {
        throw std::overflow_error("mean is outside the representable double range");
    }
    return result;
}

double estimate_pi(std::size_t samples, std::uint64_t seed) {
    if (samples == 0) {
        throw std::invalid_argument("samples must be greater than zero");
    }

    RandomNumberGenerator generator(seed);
    std::size_t points_inside_circle = 0;

    for (std::size_t i = 0; i < samples; ++i) {
        const double x = generator.uniform();
        const double y = generator.uniform();
        if (x * x + y * y <= 1.0) {
            ++points_inside_circle;
        }
    }

    return 4.0 * static_cast<double>(points_inside_circle) /
           static_cast<double>(samples);
}

double estimate_integral(
    const std::function<double(double)>& function,
    double lower,
    double upper,
    std::size_t samples,
    std::uint64_t seed
) {
    if (!function) {
        throw std::invalid_argument("function must be callable");
    }
    validate_integral_inputs(lower, upper, samples);

    RandomNumberGenerator generator(seed);
    RunningStatistics statistics;
    for (std::size_t i = 0; i < samples; ++i) {
        const double x = generator.uniform(lower, upper);
        const double value = function(x);
        require_finite(value, "function result");
        statistics.add(value);
    }

    const long double result =
        static_cast<long double>(upper - lower) * statistics.mean;
    const double converted = static_cast<double>(result);
    if (!std::isfinite(converted)) {
        throw std::overflow_error("integral estimate is outside the double range");
    }
    return converted;
}

double estimate_multidimensional_integral(
    const std::function<double(const std::vector<double>&)>& function,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    std::size_t samples,
    std::uint64_t seed
) {
    if (!function) {
        throw std::invalid_argument("function must be callable");
    }
    if (lower.empty() || lower.size() != upper.size()) {
        throw std::invalid_argument("bounds must be non-empty and have matching dimensions");
    }
    if (samples == 0) {
        throw std::invalid_argument("samples must be greater than zero");
    }

    long double volume = 1.0L;
    for (std::size_t dimension = 0; dimension < lower.size(); ++dimension) {
        require_finite(lower[dimension], "lower bound");
        require_finite(upper[dimension], "upper bound");
        if (!(lower[dimension] < upper[dimension])) {
            throw std::invalid_argument("each lower bound must be less than its upper bound");
        }
        volume *= static_cast<long double>(upper[dimension]) -
                  static_cast<long double>(lower[dimension]);
        if (!std::isfinite(volume)) {
            throw std::overflow_error("integration region volume overflowed");
        }
    }

    RandomNumberGenerator generator(seed);
    std::vector<double> point(lower.size());
    RunningStatistics statistics;
    for (std::size_t i = 0; i < samples; ++i) {
        for (std::size_t dimension = 0; dimension < lower.size(); ++dimension) {
            point[dimension] = generator.uniform(lower[dimension], upper[dimension]);
        }
        const double value = function(point);
        require_finite(value, "function result");
        statistics.add(value);
    }

    const double result = static_cast<double>(volume * statistics.mean);
    if (!std::isfinite(result)) {
        throw std::overflow_error("integral estimate is outside the double range");
    }
    return result;
}

double estimate_expected_value(const std::vector<double>& sampled_values) {
    return estimate_mean(sampled_values);
}

double estimate_probability_of_event(const std::vector<bool>& outcomes) {
    if (outcomes.empty()) {
        throw std::invalid_argument("outcomes must not be empty");
    }
    const auto successes = static_cast<std::size_t>(
        std::count(outcomes.begin(), outcomes.end(), true)
    );
    return static_cast<double>(successes) / static_cast<double>(outcomes.size());
}

double estimate_sample_variance(const std::vector<double>& values) {
    require_finite_values(values, "values");
    if (values.size() < 2) {
        throw std::invalid_argument("at least two observations are required");
    }
    RunningStatistics statistics;
    for (double value : values) {
        statistics.add(value);
    }
    return statistics.sample_variance();
}

double estimate_standard_deviation(const std::vector<double>& values) {
    return std::sqrt(estimate_sample_variance(values));
}

double estimate_standard_error(const std::vector<double>& values) {
    require_finite_values(values, "values");
    if (values.size() < 2) {
        throw std::invalid_argument("at least two observations are required");
    }
    return estimate_standard_deviation(values) /
           std::sqrt(static_cast<double>(values.size()));
}

ConfidenceInterval estimate_confidence_interval(
    const std::vector<double>& values,
    double z_score
) {
    require_finite(z_score, "z_score");
    if (z_score <= 0.0) {
        throw std::invalid_argument("z_score must be greater than zero");
    }
    const double mean = estimate_mean(values);
    const double margin = z_score * estimate_standard_error(values);
    if (!std::isfinite(margin)) {
        throw std::overflow_error("confidence interval margin is not finite");
    }
    return {mean - margin, mean + margin};
}

double estimate_covariance(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    require_matching_sizes(first, second);
    if (first.size() < 2) {
        throw std::invalid_argument("at least two paired observations are required");
    }
    require_finite_values(first, "first");
    require_finite_values(second, "second");

    RunningStatistics first_stats;
    RunningStatistics second_stats;
    long double co_moment = 0.0L;
    for (std::size_t i = 0; i < first.size(); ++i) {
        const long double x = first[i];
        const long double y = second[i];
        const long double dx = x - first_stats.mean;
        first_stats.add(first[i]);
        second_stats.add(second[i]);
        co_moment += dx * (y - second_stats.mean);
    }
    const double result = static_cast<double>(
        co_moment / static_cast<long double>(first.size() - 1)
    );
    if (!std::isfinite(result)) {
        throw std::overflow_error("covariance is outside the representable double range");
    }
    return result;
}

double estimate_correlation(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    const double first_sd = estimate_standard_deviation(first);
    const double second_sd = estimate_standard_deviation(second);
    if (first_sd == 0.0 || second_sd == 0.0) {
        throw std::invalid_argument("correlation is undefined for zero-variance data");
    }
    const double result = estimate_covariance(first, second) /
                          (first_sd * second_sd);
    return std::max(-1.0, std::min(1.0, result));
}

double estimate_weighted_mean(
    const std::vector<double>& values,
    const std::vector<double>& weights
) {
    require_matching_sizes(values, weights);
    require_finite_values(values, "values");
    require_finite_values(weights, "weights");

    long double weighted_sum = 0.0L;
    long double weight_sum = 0.0L;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (weights[i] < 0.0) {
            throw std::invalid_argument("weights must be non-negative");
        }
        weighted_sum += static_cast<long double>(values[i]) * weights[i];
        weight_sum += weights[i];
    }
    if (!(weight_sum > 0.0L)) {
        throw std::invalid_argument("at least one weight must be positive");
    }
    const double result = static_cast<double>(weighted_sum / weight_sum);
    if (!std::isfinite(result)) {
        throw std::overflow_error("weighted mean is outside the double range");
    }
    return result;
}

double estimate_quantile(const std::vector<double>& values, double probability) {
    require_finite_values(values, "values");
    require_finite(probability, "probability");
    if (probability < 0.0 || probability > 1.0) {
        throw std::invalid_argument("probability must be between zero and one");
    }

    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.size() == 1 || probability == 0.0) {
        return sorted.front();
    }
    if (probability == 1.0) {
        return sorted.back();
    }

    const double position = probability * static_cast<double>(sorted.size() - 1);
    const auto lower_index = static_cast<std::size_t>(std::floor(position));
    const auto upper_index = lower_index + 1;
    const double fraction = position - static_cast<double>(lower_index);
    return sorted[lower_index] +
           fraction * (sorted[upper_index] - sorted[lower_index]);
}

double estimate_median(const std::vector<double>& values) {
    return estimate_quantile(values, 0.5);
}

std::vector<double> estimate_batch_means(
    const std::vector<double>& values,
    std::size_t batch_size
) {
    require_finite_values(values, "values");
    if (batch_size == 0) {
        throw std::invalid_argument("batch_size must be greater than zero");
    }
    if (values.size() % batch_size != 0) {
        throw std::invalid_argument("values size must be divisible by batch_size");
    }

    std::vector<double> results;
    results.reserve(values.size() / batch_size);
    for (std::size_t start = 0; start < values.size(); start += batch_size) {
        long double sum = 0.0L;
        for (std::size_t i = start; i < start + batch_size; ++i) {
            sum += values[i];
        }
        results.push_back(static_cast<double>(sum / batch_size));
    }
    return results;
}

SequentialEstimate estimate_sequentially(
    const std::function<double(RandomNumberGenerator&)>& sampler,
    double target_half_width,
    double z_score,
    std::size_t batch_size,
    std::size_t maximum_samples,
    std::uint64_t seed
) {
    if (!sampler) {
        throw std::invalid_argument("sampler must be callable");
    }
    require_finite(target_half_width, "target_half_width");
    require_finite(z_score, "z_score");
    if (target_half_width <= 0.0 || z_score <= 0.0) {
        throw std::invalid_argument("target_half_width and z_score must be positive");
    }
    if (batch_size < 2) {
        throw std::invalid_argument("batch_size must be at least two");
    }
    if (maximum_samples < batch_size) {
        throw std::invalid_argument("maximum_samples must be at least batch_size");
    }

    RandomNumberGenerator generator(seed);
    RunningStatistics statistics;
    SequentialEstimate result{};
    result.converged = false;

    while (statistics.count < maximum_samples) {
        const std::size_t remaining = maximum_samples - statistics.count;
        const std::size_t current_batch = std::min(batch_size, remaining);
        for (std::size_t i = 0; i < current_batch; ++i) {
            const double value = sampler(generator);
            require_finite(value, "sample");
            statistics.add(value);
        }

        result.estimate = statistics.mean_as_double();
        result.samples_used = statistics.count;
        const double variance = statistics.sample_variance();
        result.standard_error =
            std::sqrt(variance / static_cast<double>(statistics.count));
        const double margin = z_score * result.standard_error;
        result.confidence_interval = {
            result.estimate - margin,
            result.estimate + margin
        };
        if (margin <= target_half_width) {
            result.converged = true;
            break;
        }
    }
    return result;
}

}