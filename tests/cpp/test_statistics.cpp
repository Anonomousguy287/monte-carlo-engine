#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>
#include <cmath>

#include "montecarlo/statistics.hpp"

TEST(StatisticsTests, CalculatesSampleVariance) {
    const std::vector<double> values{2.0, 4.0, 6.0};

    const double result = montecarlo::sample_variance(values);

    EXPECT_DOUBLE_EQ(result, 4.0);
}

TEST(StatisticsTests, CalculatesStandardError) {
    const std::vector<double> values{2.0, 4.0, 6.0};

    const double result = montecarlo::standard_error(values);

    EXPECT_NEAR(result, std::sqrt(4.0 / 3.0), 1e-12);
}

TEST(StatisticsTests, CalculatesConfidenceInterval) {
    const std::vector<double> values{2.0, 4.0, 6.0};

    const auto result =
        montecarlo::confidence_interval(values, 1.96);

    const double expected_error =
        1.96 * std::sqrt(4.0 / 3.0);

    EXPECT_NEAR(result.first, 4.0 - expected_error, 1e-12);
    EXPECT_NEAR(result.second, 4.0 + expected_error, 1e-12);
}

TEST(StatisticsTests, ConfidenceIntervalContainsMean) {
    const std::vector<double> values{10.0, 12.0, 14.0, 16.0};

    const auto result =
        montecarlo::confidence_interval(values, 1.96);

    EXPECT_LE(result.first, 13.0);
    EXPECT_GE(result.second, 13.0);
}

TEST(StatisticsTests, RejectsEmptyInput) {
    const std::vector<double> values;

    EXPECT_THROW(
        montecarlo::sample_variance(values),
        std::invalid_argument
    );
}

TEST(StatisticsTests, RejectsSingleObservation) {
    const std::vector<double> values{5.0};

    EXPECT_THROW(
        montecarlo::sample_variance(values),
        std::invalid_argument
    );
}

TEST(StatisticsTests, RejectsNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> values{1.0, nan};

    EXPECT_THROW(
        montecarlo::sample_variance(values),
        std::invalid_argument
    );
}

TEST(StatisticsTests, RejectsInvalidZScore) {
    const std::vector<double> values{1.0, 2.0, 3.0};

    EXPECT_THROW(
        montecarlo::confidence_interval(values, 0.0),
        std::invalid_argument
    );
}

TEST(StatisticsTests, RejectsInfiniteZScore) {
    const std::vector<double> values{1.0, 2.0, 3.0};

    const double infinity =
        std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        montecarlo::confidence_interval(values, infinity),
        std::invalid_argument
    );
}

TEST(StatisticsTests, ConstantValuesHaveZeroVariance) {
    const std::vector<double> values{5.0, 5.0, 5.0, 5.0};

    EXPECT_DOUBLE_EQ(
        montecarlo::sample_variance(values),
        0.0
    );
}

TEST(StatisticsTests, ConstantValuesHaveZeroStandardError) {
    const std::vector<double> values{5.0, 5.0, 5.0, 5.0};

    EXPECT_DOUBLE_EQ(
        montecarlo::standard_error(values),
        0.0
    );
}