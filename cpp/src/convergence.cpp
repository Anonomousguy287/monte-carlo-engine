/**
 * @file convergence.cpp
 * @brief Convergence histories, error analysis, repeatability checks, and precision-based stopping utilities.
 *
 * Implementation details for the declarations in the corresponding public header.
 */

#include "montecarlo/convergence.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <algorithm>

namespace montecarlo {
namespace {

void validate_finite_values(
    const std::vector<double>& values,
    const char* parameter_name
) {
    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                std::string(parameter_name) + " must contain only finite values."
            );
        }
    }
}

double checked_double(long double value, const char* description) {
    if (!std::isfinite(value) ||
        value > static_cast<long double>(std::numeric_limits<double>::max()) ||
        value < -static_cast<long double>(std::numeric_limits<double>::max())) {
        throw std::overflow_error(
            std::string(description) + " is outside the representable double range."
        );
    }
    return static_cast<double>(value);
}

struct RunningMoments {
    std::size_t count = 0;
    long double mean = 0.0L;
    long double m2 = 0.0L;

    void add(double value) {
        ++count;
        const long double observation = static_cast<long double>(value);
        const long double delta = observation - mean;
        mean += delta / static_cast<long double>(count);
        const long double delta_after_update = observation - mean;
        m2 += delta * delta_after_update;
    }

    long double sample_variance() const {
        return m2 / static_cast<long double>(count - 1);
    }
};

void validate_checkpoints(
    const std::vector<std::size_t>& checkpoints,
    std::size_t maximum
) {
    if (checkpoints.empty()) {
        throw std::invalid_argument("checkpoints must not be empty.");
    }

    std::size_t previous = 0;
    for (std::size_t checkpoint : checkpoints) {
        if (checkpoint < 2 || checkpoint > maximum) {
            throw std::invalid_argument(
                "Each checkpoint must be between 2 and values.size()."
            );
        }
        if (checkpoint <= previous) {
            throw std::invalid_argument(
                "checkpoints must be strictly increasing."
            );
        }
        previous = checkpoint;
    }
}

}  // namespace

std::vector<double> running_mean_history(
    const std::vector<double>& values
) {
    if (values.empty()) {
        throw std::invalid_argument("values must not be empty.");
    }
    validate_finite_values(values, "values");

    std::vector<double> result;
    result.reserve(values.size());

    RunningMoments moments;
    for (double value : values) {
        moments.add(value);
        result.push_back(checked_double(moments.mean, "running mean"));
    }
    return result;
}

std::vector<double> running_variance_history(
    const std::vector<double>& values
) {
    if (values.size() < 2) {
        throw std::invalid_argument(
            "At least two observations are required for running sample variance."
        );
    }
    validate_finite_values(values, "values");

    std::vector<double> result;
    result.reserve(values.size());

    RunningMoments moments;
    for (double value : values) {
        moments.add(value);
        result.push_back(
            moments.count < 2
                ? 0.0
                : checked_double(moments.sample_variance(), "running variance")
        );
    }
    return result;
}

std::vector<ConvergencePoint> convergence_history(
    const std::vector<double>& values,
    const std::vector<std::size_t>& checkpoints,
    double z_score
) {
    if (values.size() < 2) {
        throw std::invalid_argument(
            "convergence_history requires at least two observations."
        );
    }
    if (!std::isfinite(z_score) || z_score <= 0.0) {
        throw std::invalid_argument("z_score must be finite and positive.");
    }

    validate_finite_values(values, "values");
    validate_checkpoints(checkpoints, values.size());

    std::vector<ConvergencePoint> history;
    history.reserve(checkpoints.size());

    RunningMoments moments;
    std::size_t next_checkpoint = 0;

    for (std::size_t index = 0; index < values.size(); ++index) {
        moments.add(values[index]);
        const std::size_t sample_size = index + 1;

        if (next_checkpoint >= checkpoints.size() ||
            sample_size != checkpoints[next_checkpoint]) {
            continue;
        }

        const long double variance = moments.sample_variance();
        const long double standard_error =
            std::sqrt(variance / static_cast<long double>(sample_size));
        const long double margin =
            static_cast<long double>(z_score) * standard_error;
        const double estimate = checked_double(moments.mean, "estimate");
        const double error = checked_double(standard_error, "standard error");

        history.push_back({
            sample_size,
            estimate,
            error,
            checked_double(moments.mean - margin, "confidence lower bound"),
            checked_double(moments.mean + margin, "confidence upper bound")
        });

        ++next_checkpoint;
    }

    return history;
}

std::vector<ErrorPoint> error_vs_sample_size(
    const std::vector<std::size_t>& sample_sizes,
    const std::vector<double>& errors
) {
    if (sample_sizes.size() != errors.size() || sample_sizes.empty()) {
        throw std::invalid_argument(
            "sample_sizes and errors must have the same non-zero length."
        );
    }
    validate_finite_values(errors, "errors");

    std::vector<ErrorPoint> result;
    result.reserve(errors.size());

    std::size_t previous = 0;
    for (std::size_t i = 0; i < sample_sizes.size(); ++i) {
        if (sample_sizes[i] == 0 || sample_sizes[i] <= previous) {
            throw std::invalid_argument(
                "sample_sizes must be positive and strictly increasing."
            );
        }
        if (errors[i] < 0.0) {
            throw std::invalid_argument("errors must be non-negative.");
        }
        result.push_back({sample_sizes[i], errors[i]});
        previous = sample_sizes[i];
    }
    return result;
}

std::vector<double> confidence_interval_widths(
    const std::vector<ConvergencePoint>& history
) {
    std::vector<double> widths;
    widths.reserve(history.size());

    for (const ConvergencePoint& point : history) {
        if (!std::isfinite(point.confidence_lower) ||
            !std::isfinite(point.confidence_upper) ||
            point.confidence_upper < point.confidence_lower) {
            throw std::invalid_argument(
                "history contains invalid confidence interval bounds."
            );
        }
        widths.push_back(
            checked_double(
                static_cast<long double>(point.confidence_upper) -
                    static_cast<long double>(point.confidence_lower),
                "confidence interval width"
            )
        );
    }
    return widths;
}

double estimate_convergence_rate(
    const std::vector<double>& sample_sizes,
    const std::vector<double>& errors
) {
    if (sample_sizes.size() != errors.size() || sample_sizes.size() < 2) {
        throw std::invalid_argument(
            "sample_sizes and errors must have the same length of at least two."
        );
    }
    validate_finite_values(sample_sizes, "sample_sizes");
    validate_finite_values(errors, "errors");

    long double mean_log_n = 0.0L;
    long double mean_log_error = 0.0L;

    for (std::size_t i = 0; i < sample_sizes.size(); ++i) {
        if (sample_sizes[i] <= 0.0 || errors[i] <= 0.0) {
            throw std::invalid_argument(
                "sample sizes and errors must be strictly positive."
            );
        }
        mean_log_n += std::log(static_cast<long double>(sample_sizes[i]));
        mean_log_error += std::log(static_cast<long double>(errors[i]));
    }

    const long double count = static_cast<long double>(sample_sizes.size());
    mean_log_n /= count;
    mean_log_error /= count;

    long double covariance = 0.0L;
    long double variance = 0.0L;

    for (std::size_t i = 0; i < sample_sizes.size(); ++i) {
        const long double centred_n =
            std::log(static_cast<long double>(sample_sizes[i])) - mean_log_n;
        const long double centred_error =
            std::log(static_cast<long double>(errors[i])) - mean_log_error;
        covariance += centred_n * centred_error;
        variance += centred_n * centred_n;
    }

    if (variance == 0.0L) {
        throw std::invalid_argument(
            "sample_sizes must contain at least two distinct values."
        );
    }

    return checked_double(-covariance / variance, "convergence rate");
}

bool is_repeatable(
    const std::vector<double>& first,
    const std::vector<double>& second,
    double tolerance
) {
    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        throw std::invalid_argument(
            "tolerance must be finite and non-negative."
        );
    }

    if (first.size() != second.size()) {
        return false;
    }

    validate_finite_values(first, "first");
    validate_finite_values(second, "second");

    for (std::size_t i = 0; i < first.size(); ++i) {
        const double difference = std::abs(first[i] - second[i]);

        const double rounding_margin =
            4.0 * std::numeric_limits<double>::epsilon() *
            std::max({
                1.0,
                std::abs(first[i]),
                std::abs(second[i])
            });

        if (difference > tolerance + rounding_margin) {
            return false;
        }
    }

    return true;
}

std::size_t precision_stopping_sample_size(
    const std::vector<double>& values,
    double z_score,
    double target_half_width,
    std::size_t minimum_samples
) {
    if (!std::isfinite(z_score) || z_score <= 0.0) {
        throw std::invalid_argument("z_score must be finite and positive.");
    }
    if (!std::isfinite(target_half_width) || target_half_width <= 0.0) {
        throw std::invalid_argument(
            "target_half_width must be finite and positive."
        );
    }
    if (minimum_samples < 2) {
        throw std::invalid_argument("minimum_samples must be at least two.");
    }
    if (values.size() < minimum_samples) {
        throw std::invalid_argument(
            "values contains fewer observations than minimum_samples."
        );
    }
    validate_finite_values(values, "values");

    RunningMoments moments;
    for (std::size_t i = 0; i < values.size(); ++i) {
        moments.add(values[i]);
        if (moments.count < minimum_samples) {
            continue;
        }

        const long double standard_error =
            std::sqrt(moments.sample_variance() /
                      static_cast<long double>(moments.count));
        const long double half_width =
            static_cast<long double>(z_score) * standard_error;

        if (half_width <= static_cast<long double>(target_half_width)) {
            return moments.count;
        }
    }

    return values.size();
}

}  // namespace montecarlo
