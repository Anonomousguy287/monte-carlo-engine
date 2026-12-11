#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "montecarlo/estimators.hpp"

TEST(EstimatorTests, CalculatesArithmeticMean) {
    const std::vector<double> values{1.0, 2.0, 3.0, 4.0};

    EXPECT_DOUBLE_EQ(montecarlo::estimate_mean(values), 2.5);
}

TEST(EstimatorTests, CalculatesMeanOfSingleValue) {
    const std::vector<double> values{7.5};

    EXPECT_DOUBLE_EQ(montecarlo::estimate_mean(values), 7.5);
}

TEST(EstimatorTests, RejectsEmptyInput) {
    const std::vector<double> values;

    EXPECT_THROW(
        montecarlo::estimate_mean(values),
        std::invalid_argument
    );
}

TEST(EstimatorTests, EstimatesPiWithinReasonableTolerance) {
    const double estimate = montecarlo::estimate_pi(1000000, 42);

    EXPECT_NEAR(estimate, 3.141592653589793, 0.01);
}

TEST(EstimatorTests, RejectsZeroSamplesForPi) {
    EXPECT_THROW(
        montecarlo::estimate_pi(0, 42),
        std::invalid_argument
    );
}