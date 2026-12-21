"""Tests for statistics methods."""

#include "montecarlo/statistics.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace montecarlo;

TEST(StatisticsTests, CalculatesPopulationAndSampleVariance) {
    const std::vector<double> values{2.0, 4.0, 6.0};
    EXPECT_NEAR(population_variance(values), 8.0 / 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(sample_variance(values), 4.0);
}

TEST(StatisticsTests, CalculatesStandardDeviationAndStandardError) {
    const std::vector<double> values{2.0, 4.0, 6.0};
    EXPECT_DOUBLE_EQ(sample_standard_deviation(values), 2.0);
    EXPECT_NEAR(standard_error(values), std::sqrt(4.0 / 3.0), 1e-12);
}

TEST(StatisticsTests, CalculatesConfidenceInterval) {
    const std::vector<double> values{2.0, 4.0, 6.0};
    const auto result = confidence_interval(values, 1.96);
    const double expected_error = 1.96 * std::sqrt(4.0 / 3.0);
    EXPECT_NEAR(result.first, 4.0 - expected_error, 1e-12);
    EXPECT_NEAR(result.second, 4.0 + expected_error, 1e-12);
}

TEST(StatisticsTests, RejectsInvalidConfidenceIntervalInputs) {
    EXPECT_THROW(confidence_interval({1.0, 2.0}, 0.0), std::invalid_argument);
    EXPECT_THROW(confidence_interval({1.0, 2.0},
        std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW(confidence_interval({1.0}, 1.96), std::invalid_argument);
}

TEST(StatisticsTests, RejectsEmptySingleAndNonFiniteInputsAsAppropriate) {
    EXPECT_THROW(sample_variance({}), std::invalid_argument);
    EXPECT_THROW(sample_variance({5.0}), std::invalid_argument);
    EXPECT_THROW(sample_variance({1.0, std::numeric_limits<double>::quiet_NaN()}),
                 std::invalid_argument);
}

TEST(StatisticsTests, ConstantValuesHaveZeroVarianceAndStandardError) {
    const std::vector<double> values{5.0, 5.0, 5.0, 5.0};
    EXPECT_DOUBLE_EQ(population_variance(values), 0.0);
    EXPECT_DOUBLE_EQ(sample_variance(values), 0.0);
    EXPECT_DOUBLE_EQ(standard_error(values), 0.0);
}

TEST(StatisticsTests, OnlineAccumulatorMatchesBatchCalculations) {
    OnlineStatistics statistics;
    statistics.add(2.0);
    statistics.add(4.0);
    statistics.add(6.0);

    EXPECT_EQ(statistics.count(), 3U);
    EXPECT_DOUBLE_EQ(statistics.mean(), 4.0);
    EXPECT_NEAR(statistics.population_variance(), 8.0 / 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(statistics.sample_variance(), 4.0);
    EXPECT_DOUBLE_EQ(statistics.sample_standard_deviation(), 2.0);
    EXPECT_NEAR(statistics.standard_error(), std::sqrt(4.0 / 3.0), 1e-12);
}

TEST(StatisticsTests, OnlineAccumulatorCanBeUpdatedIncrementally) {
    OnlineStatistics statistics;
    statistics.add(1.0);
    EXPECT_DOUBLE_EQ(statistics.mean(), 1.0);
    statistics.add(3.0);
    statistics.add(5.0);
    EXPECT_DOUBLE_EQ(statistics.mean(), 3.0);
    EXPECT_DOUBLE_EQ(statistics.sample_variance(), 4.0);
}

TEST(StatisticsTests, OnlineAccumulatorRejectsInvalidValues) {
    OnlineStatistics statistics;
    EXPECT_THROW(statistics.add(std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    EXPECT_THROW(statistics.mean(), std::invalid_argument);
    EXPECT_THROW(statistics.sample_variance(), std::invalid_argument);
}

TEST(StatisticsTests, CalculatesCovarianceAndCorrelation) {
    const std::vector<double> x{1.0, 2.0, 3.0};
    const std::vector<double> y{2.0, 4.0, 6.0};
    EXPECT_DOUBLE_EQ(covariance(x, y), 2.0);
    EXPECT_NEAR(correlation(x, y), 1.0, 1e-12);
    EXPECT_NEAR(correlation(x, {6.0, 4.0, 2.0}), -1.0, 1e-12);
}

TEST(StatisticsTests, RejectsInvalidCovarianceAndCorrelationInputs) {
    EXPECT_THROW(covariance({1.0}, {1.0, 2.0}), std::invalid_argument);
    EXPECT_THROW(covariance({1.0}, {2.0}), std::invalid_argument);
    EXPECT_THROW(correlation({1.0, 1.0}, {2.0, 3.0}), std::invalid_argument);
}

TEST(StatisticsTests, CalculatesQuantilesMedianAndPercentiles) {
    const std::vector<double> values{4.0, 1.0, 3.0, 2.0};
    EXPECT_DOUBLE_EQ(quantile(values, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(quantile(values, 0.5), 2.5);
    EXPECT_DOUBLE_EQ(quantile(values, 1.0), 4.0);
    EXPECT_DOUBLE_EQ(median(values), 2.5);
    EXPECT_DOUBLE_EQ(percentile(values, 25.0), 1.75);
}

TEST(StatisticsTests, RejectsInvalidQuantilesAndPercentiles) {
    EXPECT_THROW(quantile({}, 0.5), std::invalid_argument);
    EXPECT_THROW(quantile({1.0, 2.0}, -0.1), std::invalid_argument);
    EXPECT_THROW(percentile({1.0, 2.0}, 101.0), std::invalid_argument);
}

TEST(StatisticsTests, CalculatesHigherOrderMoments) {
    const std::vector<double> symmetric{-2.0, -1.0, 1.0, 2.0};
    EXPECT_NEAR(skewness(symmetric), 0.0, 1e-12);
    EXPECT_NEAR(excess_kurtosis(symmetric), -1.64, 1e-12);
}

TEST(StatisticsTests, HigherMomentsAreUndefinedForConstantValues) {
    EXPECT_TRUE(std::isnan(skewness({3.0, 3.0, 3.0})));
    EXPECT_TRUE(std::isnan(excess_kurtosis({3.0, 3.0, 3.0})));
}
