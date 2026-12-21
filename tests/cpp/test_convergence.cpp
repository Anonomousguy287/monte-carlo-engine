"""Tests for convergence algorithms."""

#include "montecarlo/convergence.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

TEST(Convergence, ProducesRequestedCheckpoints) {
    const auto history = montecarlo::convergence_history(
        {1.0, 2.0, 3.0, 4.0, 5.0}, {2, 4, 5}, 1.96
    );
    ASSERT_EQ(history.size(), 3U);
    EXPECT_EQ(history[0].sample_size, 2U);
    EXPECT_EQ(history[1].sample_size, 4U);
    EXPECT_EQ(history[2].sample_size, 5U);
}

TEST(Convergence, CalculatesPrefixMean) {
    const auto history = montecarlo::convergence_history(
        {1.0, 2.0, 3.0, 4.0}, {2, 4}, 1.96
    );
    ASSERT_EQ(history.size(), 2U);
    EXPECT_DOUBLE_EQ(history[0].estimate, 1.5);
    EXPECT_DOUBLE_EQ(history[1].estimate, 2.5);
}

TEST(Convergence, ConfidenceIntervalContainsEstimate) {
    const auto history = montecarlo::convergence_history(
        {1.0, 2.0, 3.0, 4.0}, {4}, 1.96
    );
    ASSERT_EQ(history.size(), 1U);
    EXPECT_LE(history[0].confidence_lower, history[0].estimate);
    EXPECT_GE(history[0].confidence_upper, history[0].estimate);
    EXPECT_GT(history[0].standard_error, 0.0);
}

TEST(Convergence, RejectsTooFewObservations) {
    EXPECT_THROW(
        montecarlo::convergence_history({1.0}, {1}, 1.96),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsInvalidZScore) {
    EXPECT_THROW(
        montecarlo::convergence_history({1.0, 2.0}, {2}, 0.0),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsNonFiniteObservations) {
    EXPECT_THROW(
        montecarlo::convergence_history(
            {1.0, std::numeric_limits<double>::quiet_NaN()}, {2}, 1.96
        ),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsUnsortedCheckpoints) {
    EXPECT_THROW(
        montecarlo::convergence_history(
            {1.0, 2.0, 3.0, 4.0}, {3, 2}, 1.96
        ),
        std::invalid_argument
    );
}

TEST(Convergence, EstimatesInverseSquareRootRate) {
    const double rate = montecarlo::estimate_convergence_rate(
        {100.0, 400.0, 1600.0}, {0.1, 0.05, 0.025}
    );
    EXPECT_NEAR(rate, 0.5, 1e-12);
}

TEST(Convergence, RejectsNonPositiveErrors) {
    EXPECT_THROW(
        montecarlo::estimate_convergence_rate({10.0, 20.0}, {0.1, 0.0}),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsRepeatedSampleSizes) {
    EXPECT_THROW(
        montecarlo::estimate_convergence_rate({10.0, 10.0}, {0.1, 0.05}),
        std::invalid_argument
    );
}

TEST(Convergence, CalculatesRunningMeanHistory) {
    const auto means = montecarlo::running_mean_history({1.0, 2.0, 3.0});
    ASSERT_EQ(means.size(), 3U);
    EXPECT_DOUBLE_EQ(means[0], 1.0);
    EXPECT_DOUBLE_EQ(means[1], 1.5);
    EXPECT_DOUBLE_EQ(means[2], 2.0);
}

TEST(Convergence, CalculatesRunningSampleVariance) {
    const auto variances =
        montecarlo::running_variance_history({1.0, 2.0, 3.0});
    ASSERT_EQ(variances.size(), 3U);
    EXPECT_DOUBLE_EQ(variances[0], 0.0);
    EXPECT_DOUBLE_EQ(variances[1], 0.5);
    EXPECT_DOUBLE_EQ(variances[2], 1.0);
}

TEST(Convergence, CalculatesErrorAgainstSampleSize) {
    const auto points = montecarlo::error_vs_sample_size(
        {10, 100, 1000}, {0.3, 0.1, 0.03}
    );
    ASSERT_EQ(points.size(), 3U);
    EXPECT_EQ(points[1].sample_size, 100U);
    EXPECT_DOUBLE_EQ(points[2].error, 0.03);
}

TEST(Convergence, CalculatesConfidenceIntervalWidths) {
    const std::vector<montecarlo::ConvergencePoint> history{
        {10, 1.0, 0.1, 0.8, 1.2},
        {20, 1.1, 0.05, 1.0, 1.2}
    };
    const auto widths = montecarlo::confidence_interval_widths(history);
    ASSERT_EQ(widths.size(), 2U);
    EXPECT_NEAR(widths[0], 0.4, 1e-12);
    EXPECT_NEAR(widths[1], 0.2, 1e-12);
}

TEST(Convergence, ChecksRepeatability) {
    EXPECT_TRUE(montecarlo::is_repeatable({1.0, 2.0}, {1.0, 2.0}));
    EXPECT_TRUE(montecarlo::is_repeatable(
        {1.0, 2.0}, {1.0, 2.0001}, 0.0001
    ));
    EXPECT_FALSE(montecarlo::is_repeatable({1.0}, {1.1}, 0.01));
    EXPECT_FALSE(montecarlo::is_repeatable({1.0}, {1.0, 2.0}));
}

TEST(Convergence, FindsPrecisionStoppingSampleSize) {
    const std::vector<double> values(100, 5.0);
    EXPECT_EQ(
        montecarlo::precision_stopping_sample_size(values, 1.96, 0.01),
        2U
    );
}

TEST(Convergence, ReturnsAvailableSizeWhenTargetIsNotReached) {
    EXPECT_EQ(
        montecarlo::precision_stopping_sample_size(
            {0.0, 10.0, 0.0, 10.0}, 1.96, 0.0001
        ),
        4U
    );
}

TEST(Convergence, RejectsInvalidErrorHistory) {
    EXPECT_THROW(
        montecarlo::error_vs_sample_size({10, 10}, {0.1, 0.2}),
        std::invalid_argument
    );
    EXPECT_THROW(
        montecarlo::error_vs_sample_size({10, 20}, {0.1, -0.2}),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsInvalidRepeatabilityInputs) {
    EXPECT_THROW(
        montecarlo::is_repeatable({1.0}, {1.0},
                                  std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument
    );
    EXPECT_THROW(
        montecarlo::is_repeatable(
            {std::numeric_limits<double>::infinity()}, {1.0}
        ),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsInvalidPrecisionSettings) {
    EXPECT_THROW(
        montecarlo::precision_stopping_sample_size({1.0, 1.0}, 0.0, 0.1),
        std::invalid_argument
    );
    EXPECT_THROW(
        montecarlo::precision_stopping_sample_size({1.0, 1.0}, 1.96, 0.0),
        std::invalid_argument
    );
}
