/**
 * @file statistics.cpp
 * @brief Batch and online descriptive statistics, including variance and confidence intervals.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/statistics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace montecarlo {
namespace {

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

void require_nonempty(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("values must not be empty");
    }
}

void require_finite_values(const std::vector<double>& values) {
    require_nonempty(values);
    for (double value : values) {
        require_finite(value, "observation");
    }
}

double checked_result(long double value, const char* description) {
    const double result = static_cast<double>(value);
    if (!std::isfinite(result)) {
        throw std::overflow_error(std::string(description) + " is not representable as a finite double");
    }
    return result;
}

OnlineStatistics calculate_online(const std::vector<double>& values) {
    require_finite_values(values);
    OnlineStatistics statistics;
    for (double value : values) {
        statistics.add(value);
    }
    return statistics;
}

void require_matching_vectors(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    if (first.empty() || second.empty()) {
        throw std::invalid_argument("input vectors must not be empty");
    }
    if (first.size() != second.size()) {
        throw std::invalid_argument("input vectors must have the same size");
    }
    for (double value : first) {
        require_finite(value, "first observation");
    }
    for (double value : second) {
        require_finite(value, "second observation");
    }
}

}

void OnlineStatistics::add(double value) {
    require_finite(value, "value");
    if (count_ == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("observation count overflowed");
    }

    const long double x = static_cast<long double>(value);
    const long double old_count = static_cast<long double>(count_);
    const long double new_count = old_count + 1.0L;
    const long double delta = x - mean_;
    const long double delta_n = delta / new_count;
    const long double delta_n2 = delta_n * delta_n;
    const long double term1 = delta * delta_n * old_count;

    const long double old_m2 = m2_;
    const long double old_m3 = m3_;
    const long double new_m4 =
        m4_ + term1 * delta_n2 *
                  (new_count * new_count - 3.0L * new_count + 3.0L)
            + 6.0L * delta_n2 * old_m2
            - 4.0L * delta_n * old_m3;
    const long double new_m3 =
        m3_ + term1 * delta_n * (new_count - 2.0L)
            - 3.0L * delta_n * old_m2;
    const long double new_m2 = m2_ + term1;
    const long double new_mean = mean_ + delta_n;

    if (!std::isfinite(new_mean) || !std::isfinite(new_m2) ||
        !std::isfinite(new_m3) || !std::isfinite(new_m4)) {
        throw std::overflow_error("online statistical calculation overflowed");
    }

    ++count_;
    mean_ = new_mean;
    m2_ = new_m2;
    m3_ = new_m3;
    m4_ = new_m4;
}

std::size_t OnlineStatistics::count() const noexcept {
    return count_;
}

double OnlineStatistics::mean() const {
    if (count_ == 0) {
        throw std::invalid_argument("mean requires at least one observation");
    }
    return checked_result(mean_, "mean");
}

double OnlineStatistics::population_variance() const {
    if (count_ == 0) {
        throw std::invalid_argument("population variance requires observations");
    }
    return checked_result(std::max(0.0L, m2_ / static_cast<long double>(count_)),
                          "population variance");
}

double OnlineStatistics::sample_variance() const {
    if (count_ < 2) {
        throw std::invalid_argument("sample variance requires at least two observations");
    }
    return checked_result(std::max(0.0L, m2_ / static_cast<long double>(count_ - 1)),
                          "sample variance");
}

double OnlineStatistics::sample_standard_deviation() const {
    return std::sqrt(sample_variance());
}

double OnlineStatistics::standard_error() const {
    if (count_ < 2) {
        throw std::invalid_argument("standard error requires at least two observations");
    }
    return checked_result(
        std::sqrt(static_cast<long double>(sample_variance()) /
                  static_cast<long double>(count_)),
        "standard error"
    );
}

double OnlineStatistics::skewness() const {
    if (count_ < 2) {
        throw std::invalid_argument("skewness requires at least two observations");
    }
    if (m2_ == 0.0L) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const long double n = static_cast<long double>(count_);
    const long double second = m2_ / n;
    const long double third = m3_ / n;
    return checked_result(third / std::pow(second, 1.5L), "skewness");
}

double OnlineStatistics::excess_kurtosis() const {
    if (count_ < 2) {
        throw std::invalid_argument("excess kurtosis requires at least two observations");
    }
    if (m2_ == 0.0L) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const long double n = static_cast<long double>(count_);
    const long double second = m2_ / n;
    const long double fourth = m4_ / n;
    return checked_result(fourth / (second * second) - 3.0L,
                          "excess kurtosis");
}

double population_variance(const std::vector<double>& values) {
    return calculate_online(values).population_variance();
}

double sample_variance(const std::vector<double>& values) {
    return calculate_online(values).sample_variance();
}

double sample_standard_deviation(const std::vector<double>& values) {
    return calculate_online(values).sample_standard_deviation();
}

double standard_error(const std::vector<double>& values) {
    return calculate_online(values).standard_error();
}

std::pair<double, double> confidence_interval(
    const std::vector<double>& values,
    double z_score
) {
    require_finite(z_score, "z_score");
    if (z_score <= 0.0) {
        throw std::invalid_argument("z_score must be greater than zero");
    }

    const OnlineStatistics statistics = calculate_online(values);
    const double average = statistics.mean();
    const double margin = checked_result(
        static_cast<long double>(z_score) * statistics.standard_error(),
        "confidence interval margin"
    );
    return {
        checked_result(static_cast<long double>(average) - margin,
                       "confidence interval lower bound"),
        checked_result(static_cast<long double>(average) + margin,
                       "confidence interval upper bound")
    };
}

double covariance(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    require_matching_vectors(first, second);
    if (first.size() < 2) {
        throw std::invalid_argument("covariance requires at least two paired observations");
    }

    long double mean_x = 0.0L;
    long double mean_y = 0.0L;
    long double co_moment = 0.0L;
    std::size_t count = 0;

    for (std::size_t i = 0; i < first.size(); ++i) {
        ++count;
        const long double x = first[i];
        const long double y = second[i];
        const long double dx = x - mean_x;
        mean_x += dx / static_cast<long double>(count);
        const long double dy = y - mean_y;
        mean_y += dy / static_cast<long double>(count);
        co_moment += dx * (y - mean_y);
    }

    return checked_result(
        co_moment / static_cast<long double>(count - 1),
        "covariance"
    );
}

double correlation(
    const std::vector<double>& first,
    const std::vector<double>& second
) {
    require_matching_vectors(first, second);
    const double variance_x = sample_variance(first);
    const double variance_y = sample_variance(second);
    if (variance_x == 0.0 || variance_y == 0.0) {
        throw std::invalid_argument("correlation is undefined for zero-variance data");
    }

    const long double denominator =
        std::sqrt(static_cast<long double>(variance_x)) *
        std::sqrt(static_cast<long double>(variance_y));
    const double result = checked_result(
        static_cast<long double>(covariance(first, second)) / denominator,
        "correlation"
    );
    return std::max(-1.0, std::min(1.0, result));
}

double quantile(const std::vector<double>& values, double probability) {
    require_finite_values(values);
    require_finite(probability, "probability");
    if (probability < 0.0 || probability > 1.0) {
        throw std::invalid_argument("probability must be between zero and one");
    }

    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());

    if (probability == 0.0 || sorted.size() == 1) {
        return sorted.front();
    }
    if (probability == 1.0) {
        return sorted.back();
    }

    const long double position =
        static_cast<long double>(probability) *
        static_cast<long double>(sorted.size() - 1);
    const std::size_t lower_index =
        static_cast<std::size_t>(std::floor(position));
    const std::size_t upper_index = lower_index + 1;
    const long double fraction = position - static_cast<long double>(lower_index);
    const long double interpolated =
        static_cast<long double>(sorted[lower_index]) * (1.0L - fraction) +
        static_cast<long double>(sorted[upper_index]) * fraction;
    return checked_result(interpolated, "quantile");
}

double median(const std::vector<double>& values) {
    return quantile(values, 0.5);
}

double percentile(const std::vector<double>& values, double percentile_value) {
    require_finite(percentile_value, "percentile");
    if (percentile_value < 0.0 || percentile_value > 100.0) {
        throw std::invalid_argument("percentile must be between zero and one hundred");
    }
    return quantile(values, percentile_value / 100.0);
}

double skewness(const std::vector<double>& values) {
    return calculate_online(values).skewness();
}

double excess_kurtosis(const std::vector<double>& values) {
    return calculate_online(values).excess_kurtosis();
}

}
