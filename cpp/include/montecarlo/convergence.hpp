#pragma once

/**
 * @file convergence.hpp
 * @brief Utilities for inspecting Monte Carlo convergence.
 *
 * Provides running-statistic histories, checkpoint-based convergence
 * summaries, error scaling analysis, repeatability checks and
 * precision-based stopping diagnostics.
 */

#include <cstddef>
#include <vector>

namespace montecarlo {

/**
 * @brief Estimate and uncertainty summary at a sample-size checkpoint.
 *
 * Stores the running mean, standard error and confidence interval
 * calculated at a requested sample size.
 */
struct ConvergencePoint {
    std::size_t sample_size;  ///< Number of observations used.
    double estimate;          ///< Running sample mean.
    double standard_error;    ///< Estimated standard error of the mean.
    double confidence_lower;  ///< Lower confidence interval bound.
    double confidence_upper;  ///< Upper confidence interval bound.
};

/**
 * @brief Error value associated with a particular sample size.
 */
struct ErrorPoint {
    std::size_t sample_size;  ///< Number of observations used.
    double error;             ///< Error value associated with this sample size.
};

/**
 * @brief Calculate the running sample mean after each observation.
 *
 * Uses an online running-mean algorithm and returns one value for every
 * input observation.
 *
 * @param values Non-empty sequence of finite observations.
 *
 * @return Running means, with element `i` representing the mean of the
 * first `i + 1` observations.
 *
 * @throws std::invalid_argument If `values` is empty or contains a
 * non-finite observation.
 * @throws std::overflow_error If a running mean cannot be represented
 * as a finite `double`.
 */
std::vector<double> running_mean_history(
    const std::vector<double>& values
);

/**
 * @brief Calculate the running sample variance after each observation.
 *
 * Uses an online running-moments algorithm. The first returned value is
 * `0.0`, since sample variance requires at least two observations.
 *
 * @param values Sequence of at least two finite observations.
 *
 * @return Running sample variances. The first element is `0.0`;
 * subsequent elements contain the sample variance of the observations
 * seen so far.
 *
 * @throws std::invalid_argument If fewer than two observations are
 * supplied or any observation is non-finite.
 * @throws std::overflow_error If a running variance cannot be represented
 * as a finite `double`.
 */
std::vector<double> running_variance_history(
    const std::vector<double>& values
);

/**
 * @brief Build convergence summaries at selected sample-size checkpoints.
 *
 * Processes the observations in order and records the running mean,
 * standard error and confidence interval whenever a requested checkpoint
 * is reached.
 *
 * The confidence interval uses the supplied z-score and the estimated
 * standard error of the sample mean:
 *
 *     estimate +/- z_score * standard_error
 *
 * @param values At least two finite observations.
 * @param checkpoints Non-empty, strictly increasing sample sizes.
 * Each checkpoint must be at least 2 and no greater than `values.size()`.
 * @param z_score Positive finite multiplier used to calculate the
 * confidence interval.
 *
 * @return One `ConvergencePoint` for each requested checkpoint, in
 * checkpoint order.
 *
 * @throws std::invalid_argument If fewer than two observations are
 * supplied, `z_score` is non-finite or non-positive, or the checkpoints
 * are empty, out of range, or not strictly increasing.
 * @throws std::overflow_error If an estimate, standard error or
 * confidence interval bound cannot be represented as a finite `double`.
 *
 * @note The confidence interval is based on a normal approximation.
 * Its interpretation depends on the suitability of that approximation
 * for the underlying sampling process.
 */
std::vector<ConvergencePoint> convergence_history(
    const std::vector<double>& values,
    const std::vector<std::size_t>& checkpoints,
    double z_score
);

/**
 * @brief Associate error measurements with increasing sample sizes.
 *
 * Validates and packages corresponding sample-size and error values.
 * Sample sizes must be positive and strictly increasing, while errors
 * must be finite and non-negative.
 *
 * @param sample_sizes Positive, strictly increasing sample sizes.
 * @param errors Corresponding finite, non-negative error measurements.
 * Must have the same non-zero length as `sample_sizes`.
 *
 * @return Error measurements represented as `ErrorPoint` objects.
 *
 * @throws std::invalid_argument If the inputs are empty, have different
 * lengths, contain non-finite or negative errors, or sample sizes are
 * zero or not strictly increasing.
 */
std::vector<ErrorPoint> error_vs_sample_size(
    const std::vector<std::size_t>& sample_sizes,
    const std::vector<double>& errors
);

/**
 * @brief Calculate confidence interval widths from convergence history.
 *
 * Calculates the difference between the upper and lower confidence
 * bounds for each supplied convergence point.
 *
 * @param history Convergence points with finite, valid confidence
 * interval bounds.
 *
 * @return Confidence interval widths in the same order as `history`.
 *
 * @throws std::invalid_argument If any confidence bound is non-finite
 * or an upper bound is smaller than its lower bound.
 * @throws std::overflow_error If a confidence interval width cannot
 * be represented as a finite `double`.
 */
std::vector<double> confidence_interval_widths(
    const std::vector<ConvergencePoint>& history
);

/**
 * @brief Estimate the convergence rate from error measurements.
 *
 * Fits a linear relationship to the logarithms of sample sizes and
 * corresponding errors using least squares.
 *
 * The returned value is the negative of the fitted log-log slope.
 * For example, an error relationship proportional to N^(-1/2)
 * corresponds approximately to a convergence rate of 0.5.
 *
 * @param sample_sizes At least two positive, finite sample-size values.
 * They must contain at least two distinct values.
 * @param errors Corresponding positive, finite error measurements.
 * Must have the same length as `sample_sizes`.
 *
 * @return Estimated convergence rate from the log-log regression.
 *
 * @throws std::invalid_argument If the inputs have different lengths,
 * contain fewer than two pairs, contain non-positive or non-finite
 * values, or all sample sizes are identical.
 * @throws std::overflow_error If the estimated rate cannot be represented
 * as a finite `double`.
 *
 * @note This is an empirical rate estimate based on the supplied data.
 * Its reliability depends on the quality and range of the measurements
 * and how well a log-log linear relationship describes them.
 */
double estimate_convergence_rate(
    const std::vector<double>& sample_sizes,
    const std::vector<double>& errors
);

/**
 * @brief Compare two sequences to check numerical repeatability.
 *
 * Compares corresponding elements using the supplied absolute tolerance
 * together with a small floating-point rounding margin.
 *
 * If the vectors have different lengths, they are considered not
 * repeatable.
 *
 * @param first First sequence of finite values.
 * @param second Second sequence of finite values.
 * @param tolerance Non-negative finite absolute tolerance. Defaults to
 * zero, in which case only the floating-point rounding margin is allowed.
 *
 * @return `true` if the sequences have equal lengths and all corresponding
 * values agree within the allowed tolerance; otherwise `false`.
 *
 * @throws std::invalid_argument If `tolerance` is negative or non-finite,
 * or if either equal-length input sequence contains a non-finite value.
 *
 * @note This checks numerical agreement between two result sequences.
 * It does not independently establish statistical reproducibility or
 * guarantee identical random-number streams.
 */
bool is_repeatable(
    const std::vector<double>& first,
    const std::vector<double>& second,
    double tolerance = 0.0
);

/**
 * @brief Find the first sample size meeting a target precision.
 *
 * Evaluates the estimated confidence-interval half-width as observations
 * are processed in order. Returns the first sample count, at or above
 * `minimum_samples`, for which the estimated half-width is no greater
 * than `target_half_width`.
 *
 * The half-width is calculated using:
 *
 *     z_score * standard_error
 *
 * @param values Finite observations to process. Must contain at least
 * `minimum_samples` elements.
 * @param z_score Positive finite multiplier used to calculate the
 * estimated confidence-interval half-width.
 * @param target_half_width Positive finite target for the estimated
 * confidence-interval half-width.
 * @param minimum_samples Minimum number of observations required before
 * checking the precision target. Must be at least 2. Defaults to 2.
 *
 * @return The first sample count meeting the precision target. If the
 * target is not met, returns `values.size()`.
 *
 * @throws std::invalid_argument If `z_score` or `target_half_width` is
 * non-finite or non-positive, `minimum_samples` is less than 2,
 * insufficient observations are supplied, or any observation is
 * non-finite.
 *
 * @note This is a normal-approximation precision diagnostic. Repeatedly
 * checking the estimated interval as observations arrive does not
 * guarantee a specified sequential confidence level.
 */
std::size_t precision_stopping_sample_size(
    const std::vector<double>& values,
    double z_score,
    double target_half_width,
    std::size_t minimum_samples = 2
);

}