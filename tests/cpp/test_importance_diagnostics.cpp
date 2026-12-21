"""Tests for importance diagnostics algorithms."""

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "montecarlo/importance_diagnostics.hpp"

TEST(ImportanceDiagnosticsTests, EqualWeightsGiveFullEffectiveSampleSize) {
    const std::vector<double> weights{1.0, 1.0, 1.0, 1.0};

    EXPECT_DOUBLE_EQ(
        montecarlo::effective_sample_size(weights),
        4.0
    );
}

TEST(ImportanceDiagnosticsTests, CalculatesEffectiveSampleSize) {
    const std::vector<double> weights{1.0, 2.0, 1.0};

    EXPECT_NEAR(
        montecarlo::effective_sample_size(weights),
        16.0 / 6.0,
        1e-12
    );
}

TEST(ImportanceDiagnosticsTests, OnePositiveWeightGivesEssOfOne) {
    const std::vector<double> weights{0.0, 0.0, 5.0, 0.0};

    EXPECT_DOUBLE_EQ(
        montecarlo::effective_sample_size(weights),
        1.0
    );
}

TEST(ImportanceDiagnosticsTests, CalculatesMaximumNormalisedWeight) {
    const std::vector<double> weights{1.0, 2.0, 1.0};

    EXPECT_DOUBLE_EQ(
        montecarlo::max_normalised_weight(weights),
        0.5
    );
}

TEST(ImportanceDiagnosticsTests, NormalisesWeights) {
    const std::vector<double> weights{1.0, 2.0, 1.0};

    const auto result =
        montecarlo::normalised_importance_weights(weights);

    ASSERT_EQ(result.size(), 3);
    EXPECT_DOUBLE_EQ(result[0], 0.25);
    EXPECT_DOUBLE_EQ(result[1], 0.5);
    EXPECT_DOUBLE_EQ(result[2], 0.25);
}

TEST(ImportanceDiagnosticsTests, NormalisedWeightsSumToOne) {
    const std::vector<double> weights{2.0, 3.0, 5.0};

    const auto result =
        montecarlo::normalised_importance_weights(weights);

    double total = 0.0;

    for (double weight : result) {
        total += weight;
    }

    EXPECT_NEAR(total, 1.0, 1e-12);
}

TEST(ImportanceDiagnosticsTests, AllowsZeroWeights) {
    const std::vector<double> weights{0.0, 2.0, 0.0};

    const auto result =
        montecarlo::normalised_importance_weights(weights);

    EXPECT_DOUBLE_EQ(result[0], 0.0);
    EXPECT_DOUBLE_EQ(result[1], 1.0);
    EXPECT_DOUBLE_EQ(result[2], 0.0);
}

TEST(ImportanceDiagnosticsTests, RejectsEmptyWeights) {
    const std::vector<double> weights;

    EXPECT_THROW(
        montecarlo::effective_sample_size(weights),
        std::invalid_argument
    );
}

TEST(ImportanceDiagnosticsTests, RejectsAllZeroWeights) {
    const std::vector<double> weights{0.0, 0.0, 0.0};

    EXPECT_THROW(
        montecarlo::effective_sample_size(weights),
        std::invalid_argument
    );
}

TEST(ImportanceDiagnosticsTests, RejectsNegativeWeights) {
    const std::vector<double> weights{1.0, -1.0};

    EXPECT_THROW(
        montecarlo::effective_sample_size(weights),
        std::invalid_argument
    );
}

TEST(ImportanceDiagnosticsTests, RejectsNonFiniteWeights) {
    const double infinity =
        std::numeric_limits<double>::infinity();

    const std::vector<double> weights{1.0, infinity};

    EXPECT_THROW(
        montecarlo::effective_sample_size(weights),
        std::invalid_argument
    );
}

TEST(ImportanceDiagnosticsTests, HandlesVeryLargeWeights) {
    const std::vector<double> weights{
        1e300, 2e300, 1e300
    };

    EXPECT_NEAR(
        montecarlo::effective_sample_size(weights),
        16.0 / 6.0,
        1e-12
    );
}