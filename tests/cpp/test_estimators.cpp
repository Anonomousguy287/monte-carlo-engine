"""Tests for estimation algorithms."""

#include "montecarlo/estimators.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace montecarlo;

TEST(EstimatorTests, CalculatesArithmeticMean) {
    EXPECT_DOUBLE_EQ(estimate_mean({1.0, 2.0, 3.0, 4.0}), 2.5);
    EXPECT_DOUBLE_EQ(estimate_mean({7.5}), 7.5);
}

TEST(EstimatorTests, RejectsInvalidMeanInput) {
    EXPECT_THROW(estimate_mean({}), std::invalid_argument);
    EXPECT_THROW(estimate_mean({1.0, std::numeric_limits<double>::infinity()}),
                 std::invalid_argument);
}

TEST(EstimatorTests, EstimatesPiReproducibly) {
    const double first = estimate_pi(1000000, 42);
    const double second = estimate_pi(1000000, 42);
    EXPECT_DOUBLE_EQ(first, second);
    EXPECT_NEAR(first, 3.141592653589793, 0.01);
    EXPECT_THROW(estimate_pi(0, 42), std::invalid_argument);
}

TEST(EstimatorTests, EstimatesOneDimensionalIntegral) {
    const double result = estimate_integral(
        [](double x) { return x * x; }, 0.0, 1.0, 200000, 123
    );
    EXPECT_NEAR(result, 1.0 / 3.0, 0.005);
    EXPECT_THROW(estimate_integral({}, 0.0, 1.0, 10, 1), std::invalid_argument);
}

TEST(EstimatorTests, EstimatesMultidimensionalIntegral) {
    const double result = estimate_multidimensional_integral(
        [](const std::vector<double>& x) { return x[0] + x[1]; },
        {0.0, 0.0}, {1.0, 1.0}, 100000, 123
    );
    EXPECT_NEAR(result, 1.0, 0.01);
}

TEST(EstimatorTests, EstimatesExpectedValueAndEventProbability) {
    EXPECT_DOUBLE_EQ(estimate_expected_value({1.0, 2.0, 3.0}), 2.0);
    EXPECT_DOUBLE_EQ(estimate_probability_of_event({true, false, true, true}), 0.75);
    EXPECT_THROW(estimate_probability_of_event({}), std::invalid_argument);
}

TEST(EstimatorTests, CalculatesSampleStatisticsAndConfidenceInterval) {
    const std::vector<double> values{1.0, 2.0, 3.0, 4.0};
    EXPECT_NEAR(estimate_sample_variance(values), 5.0 / 3.0, 1e-12);
    EXPECT_NEAR(estimate_standard_deviation(values), std::sqrt(5.0 / 3.0), 1e-12);
    EXPECT_NEAR(estimate_standard_error(values), std::sqrt(5.0 / 3.0) / 2.0, 1e-12);

    const auto interval = estimate_confidence_interval(values, 1.96);
    EXPECT_LT(interval.lower, 2.5);
    EXPECT_GT(interval.upper, 2.5);
    EXPECT_THROW(estimate_sample_variance({1.0}), std::invalid_argument);
}

TEST(EstimatorTests, CalculatesCovarianceAndCorrelation) {
    const std::vector<double> x{1.0, 2.0, 3.0};
    const std::vector<double> y{2.0, 4.0, 6.0};
    EXPECT_NEAR(estimate_covariance(x, y), 2.0, 1e-12);
    EXPECT_NEAR(estimate_correlation(x, y), 1.0, 1e-12);
    EXPECT_THROW(estimate_covariance({1.0}, {1.0, 2.0}), std::invalid_argument);
    EXPECT_THROW(estimate_correlation({1.0, 1.0}, {2.0, 3.0}),
                 std::invalid_argument);
}

TEST(EstimatorTests, CalculatesWeightedMean) {
    EXPECT_DOUBLE_EQ(estimate_weighted_mean({1.0, 3.0}, {1.0, 3.0}), 2.5);
    EXPECT_THROW(estimate_weighted_mean({1.0, 2.0}, {0.0, 0.0}),
                 std::invalid_argument);
    EXPECT_THROW(estimate_weighted_mean({1.0}, {-1.0}), std::invalid_argument);
}

TEST(EstimatorTests, CalculatesQuantilesAndMedian) {
    EXPECT_DOUBLE_EQ(estimate_quantile({4.0, 1.0, 3.0, 2.0}, 0.5), 2.5);
    EXPECT_DOUBLE_EQ(estimate_median({1.0, 2.0, 3.0}), 2.0);
    EXPECT_DOUBLE_EQ(estimate_quantile({1.0, 2.0, 3.0}, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(estimate_quantile({1.0, 2.0, 3.0}, 1.0), 3.0);
    EXPECT_THROW(estimate_quantile({1.0}, 1.5), std::invalid_argument);
}

TEST(EstimatorTests, CalculatesBatchMeans) {
    const auto means = estimate_batch_means({1.0, 3.0, 5.0, 7.0}, 2);
    ASSERT_EQ(means.size(), 2U);
    EXPECT_DOUBLE_EQ(means[0], 2.0);
    EXPECT_DOUBLE_EQ(means[1], 6.0);
    EXPECT_THROW(estimate_batch_means({1.0, 2.0, 3.0}, 2),
                 std::invalid_argument);
}

TEST(EstimatorTests, SequentialEstimationStopsAtPrecisionTarget) {
    const auto result = estimate_sequentially(
        [](RandomNumberGenerator& rng) { return rng.uniform(-1.0, 1.0); },
        0.02, 1.96, 100, 100000, 42
    );
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.samples_used, 100000U);
    EXPECT_LE(result.confidence_interval.upper - result.confidence_interval.lower,
              0.04 + 1e-12);
}

TEST(EstimatorTests, SequentialEstimationReportsMaximumSampleLimit) {
    const auto result = estimate_sequentially(
        [](RandomNumberGenerator& rng) { return rng.uniform(-1.0, 1.0); },
        1e-12, 1.96, 10, 20, 42
    );
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.samples_used, 20U);
}

TEST(EstimatorTests, RejectsInvalidSequentialOptions) {
    const auto sampler = [](RandomNumberGenerator& rng) { return rng.uniform(); };
    EXPECT_THROW(estimate_sequentially(sampler, 0.0, 1.96, 10, 100, 1),
                 std::invalid_argument);
    EXPECT_THROW(estimate_sequentially(sampler, 0.1, 1.96, 1, 100, 1),
                 std::invalid_argument);
}
