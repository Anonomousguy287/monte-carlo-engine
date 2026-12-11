#include "montecarlo/numerical_utils.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

TEST(NumericalUtils, DetectsFiniteValues) {
    EXPECT_TRUE(montecarlo::all_finite({1.0, -2.0, 0.0}));
    EXPECT_FALSE(montecarlo::all_finite({
        1.0,
        std::numeric_limits<double>::infinity()
    }));
    EXPECT_FALSE(montecarlo::all_finite({
        std::numeric_limits<double>::quiet_NaN()
    }));
}

TEST(NumericalUtils, CompensatedSumHandlesSmallTerms) {
    const std::vector<double> values = {1.0e16, 1.0, -1.0e16};
    EXPECT_DOUBLE_EQ(montecarlo::compensated_sum(values), 1.0);
}

TEST(NumericalUtils, CompensatedMeanCalculatesMean) {
    EXPECT_DOUBLE_EQ(
        montecarlo::compensated_mean({2.0, 4.0, 6.0}),
        4.0
    );
}

TEST(NumericalUtils, CompensatedMeanRejectsEmptyInput) {
    EXPECT_THROW(
        montecarlo::compensated_mean({}),
        std::invalid_argument
    );
}

TEST(NumericalUtils, CompensatedSumRejectsNonFiniteInput) {
    EXPECT_THROW(
        montecarlo::compensated_sum({
            1.0,
            std::numeric_limits<double>::quiet_NaN()
        }),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidateFiniteRejectsInfinity) {
    EXPECT_THROW(
        montecarlo::validate_finite(
            std::numeric_limits<double>::infinity(),
            "value"
        ),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidatePositiveAcceptsPositiveValues) {
    EXPECT_NO_THROW(montecarlo::validate_positive(0.5, "rate"));
}

TEST(NumericalUtils, ValidatePositiveRejectsZero) {
    EXPECT_THROW(
        montecarlo::validate_positive(0.0, "rate"),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidateNonNegativeRejectsNegativeValues) {
    EXPECT_THROW(
        montecarlo::validate_non_negative(-0.1, "scale"),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidateProbabilityAcceptsEndpoints) {
    EXPECT_NO_THROW(montecarlo::validate_probability(0.0, "p"));
    EXPECT_NO_THROW(montecarlo::validate_probability(1.0, "p"));
}

TEST(NumericalUtils, ValidateProbabilityRejectsOutOfRangeValues) {
    EXPECT_THROW(
        montecarlo::validate_probability(1.1, "p"),
        std::invalid_argument
    );
}
