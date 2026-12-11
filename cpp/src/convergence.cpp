#include "montecarlo/convergence.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace montecarlo {
namespace {

void validate_finite_values(const std::vector<double>& values,
                            const char* parameter_name) {
    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                std::string(parameter_name) + " must contain only finite values."
            );
        }
    }
}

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

    if (checkpoints.empty()) {
        throw std::invalid_argument("checkpoints must not be empty.");
    }

    std::size_t previous_checkpoint = 0;
    for (std::size_t checkpoint : checkpoints) {
        if (checkpoint < 2 || checkpoint > values.size()) {
            throw std::invalid_argument(
                "Each checkpoint must be between 2 and values.size()."
            );
        }
        if (checkpoint <= previous_checkpoint) {
            throw std::invalid_argument(
                "checkpoints must be strictly increasing."
            );
        }
        previous_checkpoint = checkpoint;
    }

    std::vector<ConvergencePoint> history;
    history.reserve(checkpoints.size());

    std::size_t next_checkpoint_index = 0;
    double mean = 0.0;
    double sum_squared_deviations = 0.0;

    for (std::size_t index = 0; index < values.size(); ++index) {
        const double value = values[index];
        const double count = static_cast<double>(index + 1);
        const double delta = value - mean;
        mean += delta / count;
        const double delta_after_update = value - mean;
        sum_squared_deviations += delta * delta_after_update;

        const std::size_t sample_size = index + 1;
        if (next_checkpoint_index >= checkpoints.size() ||
            sample_size != checkpoints[next_checkpoint_index]) {
            continue;
        }

        const double sample_variance =
            sum_squared_deviations / static_cast<double>(sample_size - 1);
        const double standard_error =
            std::sqrt(sample_variance / static_cast<double>(sample_size));
        const double margin = z_score * standard_error;

        history.push_back({
            sample_size,
            mean,
            standard_error,
            mean - margin,
            mean + margin
        });

        ++next_checkpoint_index;
    }

    return history;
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

    double mean_log_n = 0.0;
    double mean_log_error = 0.0;

    for (std::size_t index = 0; index < sample_sizes.size(); ++index) {
        if (sample_sizes[index] <= 0.0 || errors[index] <= 0.0) {
            throw std::invalid_argument(
                "sample sizes and errors must be strictly positive."
            );
        }

        mean_log_n += std::log(sample_sizes[index]);
        mean_log_error += std::log(errors[index]);
    }

    const double count = static_cast<double>(sample_sizes.size());
    mean_log_n /= count;
    mean_log_error /= count;

    double covariance = 0.0;
    double variance = 0.0;

    for (std::size_t index = 0; index < sample_sizes.size(); ++index) {
        const double centred_log_n = std::log(sample_sizes[index]) - mean_log_n;
        const double centred_log_error =
            std::log(errors[index]) - mean_log_error;

        covariance += centred_log_n * centred_log_error;
        variance += centred_log_n * centred_log_n;
    }

    if (variance == 0.0) {
        throw std::invalid_argument(
            "sample_sizes must contain at least two distinct values."
        );
    }

    const double slope = covariance / variance;
    return -slope;
}

}
