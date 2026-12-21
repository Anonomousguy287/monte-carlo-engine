#pragma once

/**
 * @file convergence.hpp
 * @brief Utilities for inspecting Monte Carlo convergence.
 *
 * Builds running-statistic histories and checkpoint summaries, compares
 * errors across sample sizes, and provides simple convergence and stopping
 * diagnostics.
 */

#include <cstddef>
#include <vector>

namespace montecarlo {

/// Estimate and uncertainty summary at a requested sample-size checkpoint.
struct ConvergencePoint {
    std::size_t sample_size;
    double estimate;
    double standard_error;
    double confidence_lower;
    double confidence_upper;
};

/// Error value associated with a particular sample size.
struct ErrorPoint {
    std::size_t sample_size;
    double error;
};

// Running summaries and checkpoint-based convergence history.
std::vector<double> running_mean_history(
    const std::vector<double>& values
);

std::vector<double> running_variance_history(
    const std::vector<double>& values
);

std::vector<ConvergencePoint> convergence_history(
    const std::vector<double>& values,
    const std::vector<std::size_t>& checkpoints,
    double z_score
);

std::vector<ErrorPoint> error_vs_sample_size(
    const std::vector<std::size_t>& sample_sizes,
    const std::vector<double>& errors
);

std::vector<double> confidence_interval_widths(
    const std::vector<ConvergencePoint>& history
);

// Error scaling, repeatability, and precision-based stopping helpers.
double estimate_convergence_rate(
    const std::vector<double>& sample_sizes,
    const std::vector<double>& errors
);

bool is_repeatable(
    const std::vector<double>& first,
    const std::vector<double>& second,
    double tolerance = 0.0
);

std::size_t precision_stopping_sample_size(
    const std::vector<double>& values,
    double z_score,
    double target_half_width,
    std::size_t minimum_samples = 2
);

}