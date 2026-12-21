"""Tests for numerical utilities."""

#include "montecarlo/numerical_utils.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

TEST(NumericalUtils, DetectsFiniteValues) {
    EXPECT_TRUE(
        montecarlo::all_finite({1.0, -2.0, 0.0})
    );

    EXPECT_FALSE(
        montecarlo::all_finite({
            1.0,
            std::numeric_limits<double>::infinity()
        })
    );

    EXPECT_FALSE(
        montecarlo::all_finite({
            std::numeric_limits<double>::quiet_NaN()
        })
    );
}

TEST(NumericalUtils, EmptyVectorIsFinite) {
    EXPECT_TRUE(montecarlo::all_finite({}));
}

TEST(NumericalUtils, ValidateFiniteValuesAcceptsFiniteInput) {
    EXPECT_NO_THROW(
        montecarlo::validate_finite_values(
            {1.0, -2.0, 3.0},
            "values"
        )
    );
}

TEST(NumericalUtils, ValidateFiniteValuesRejectsNonFiniteInput) {
    EXPECT_THROW(
        montecarlo::validate_finite_values(
            {
                1.0,
                std::numeric_limits<double>::infinity()
            },
            "values"
        ),
        std::invalid_argument
    );
}

TEST(NumericalUtils, CompensatedSumHandlesSmallTerms) {
    const std::vector<double> values = {
        1.0e16,
        1.0,
        -1.0e16
    };

    EXPECT_DOUBLE_EQ(
        montecarlo::compensated_sum(values),
        1.0
    );
}

TEST(NumericalUtils, CompensatedSumHandlesEmptyInput) {
    EXPECT_DOUBLE_EQ(
        montecarlo::compensated_sum({}),
        0.0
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

TEST(NumericalUtils, CompensatedSumDetectsOverflow) {
    const double largest =
        std::numeric_limits<double>::max();

    EXPECT_THROW(
        montecarlo::compensated_sum({
            largest,
            largest
        }),
        std::overflow_error
    );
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

TEST(NumericalUtils, CompensatedMeanRejectsNonFiniteInput) {
    EXPECT_THROW(
        montecarlo::compensated_mean({
            1.0,
            std::numeric_limits<double>::infinity()
        }),
        std::invalid_argument
    );
}

TEST(NumericalUtils, CompensatedMeanHandlesLargeFiniteValues) {
    const double largest =
        std::numeric_limits<double>::max();

    EXPECT_DOUBLE_EQ(
        montecarlo::compensated_mean({largest, largest}),
        largest
    );
}

TEST(NumericalUtils, ValidateFiniteAcceptsFiniteValues) {
    EXPECT_NO_THROW(
        montecarlo::validate_finite(2.5, "value")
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

TEST(NumericalUtils, ValidateFiniteRejectsNaN) {
    EXPECT_THROW(
        montecarlo::validate_finite(
            std::numeric_limits<double>::quiet_NaN(),
            "value"
        ),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidatePositiveAcceptsPositiveValues) {
    EXPECT_NO_THROW(
        montecarlo::validate_positive(0.5, "rate")
    );
}

TEST(NumericalUtils, ValidatePositiveRejectsZero) {
    EXPECT_THROW(
        montecarlo::validate_positive(0.0, "rate"),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidatePositiveRejectsNegativeValues) {
    EXPECT_THROW(
        montecarlo::validate_positive(-1.0, "rate"),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidateNonNegativeAcceptsZero) {
    EXPECT_NO_THROW(
        montecarlo::validate_non_negative(0.0, "scale")
    );
}

TEST(NumericalUtils, ValidateNonNegativeRejectsNegativeValues) {
    EXPECT_THROW(
        montecarlo::validate_non_negative(-0.1, "scale"),
        std::invalid_argument
    );
}

TEST(NumericalUtils, ValidateProbabilityAcceptsEndpoints) {
    EXPECT_NO_THROW(
        montecarlo::validate_probability(0.0, "p")
    );

    EXPECT_NO_THROW(
        montecarlo::validate_probability(1.0, "p")
    );
}

TEST(NumericalUtils, ValidateProbabilityAcceptsInteriorValue) {
    EXPECT_NO_THROW(
        montecarlo::validate_probability(0.5, "p")
    );
}

TEST(NumericalUtils, ValidateProbabilityRejectsOutOfRangeValues) {
    EXPECT_THROW(
        montecarlo::validate_probability(1.1, "p"),
        std::invalid_argument
    );

    EXPECT_THROW(
        montecarlo::validate_probability(-0.1, "p"),
        std::invalid_argument
    );
}
