"""Tests for variance reduction algorithms."""

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "montecarlo/variance_reduction.hpp"

TEST(VarianceReductionTests, GeneratesRequestedNumberOfPairs) {
    EXPECT_EQ(montecarlo::antithetic_samples(100, 42).size(), 200);
}

TEST(VarianceReductionTests, GeneratesValuesWithinUnitInterval) {
    for (double value : montecarlo::antithetic_samples(1000, 42)) {
        EXPECT_GE(value, 0.0);
        EXPECT_LE(value, 1.0);
    }
}

TEST(VarianceReductionTests, GeneratesAntitheticPairs) {
    const auto values = montecarlo::antithetic_samples(1000, 42);
    for (std::size_t i = 0; i < values.size(); i += 2) {
        EXPECT_NEAR(values[i] + values[i + 1], 1.0, 1e-15);
    }
}

TEST(VarianceReductionTests, SameSeedProducesSameSequence) {
    EXPECT_EQ(montecarlo::antithetic_samples(100, 42),
              montecarlo::antithetic_samples(100, 42));
}

TEST(VarianceReductionTests, DifferentSeedsProduceDifferentSequences) {
    EXPECT_NE(montecarlo::antithetic_samples(100, 42),
              montecarlo::antithetic_samples(100, 123));
}

TEST(VarianceReductionTests, AllowsZeroPairs) {
    EXPECT_TRUE(montecarlo::antithetic_samples(0, 42).empty());
}

TEST(VarianceReductionTests, CalculatesMeanOfAntitheticPairs) {
    EXPECT_NEAR(montecarlo::estimate_mean_antithetic({0.2, 0.8, 0.1, 0.9, 0.3, 0.7}),
                0.5, 1e-12);
}

TEST(VarianceReductionTests, RejectsEmptyAntitheticInput) {
    EXPECT_THROW(montecarlo::estimate_mean_antithetic({}), std::invalid_argument);
}

TEST(VarianceReductionTests, RejectsIncompleteAntitheticPairs) {
    EXPECT_THROW(montecarlo::estimate_mean_antithetic({0.2, 0.8, 0.4}),
                 std::invalid_argument);
}

TEST(VarianceReductionTests, RejectsNonFiniteAntitheticValues) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(montecarlo::estimate_mean_antithetic({0.2, nan}), std::invalid_argument);
}

TEST(VarianceReductionTests, CalculatesControlVariateEstimateWithSuppliedBeta) {
    const std::vector<double> x{2.0, 4.0, 6.0};
    const std::vector<double> y{1.0, 2.0, 3.0};
    EXPECT_NEAR(montecarlo::estimate_control_variate(x, y, 2.0, 1.5), 4.0, 1e-12);
}

TEST(VarianceReductionTests, EstimatesOptimalControlBeta) {
    const std::vector<double> x{3.0, 5.0, 7.0, 9.0};
    const std::vector<double> y{1.0, 2.0, 3.0, 4.0};
    EXPECT_NEAR(montecarlo::estimate_optimal_control_beta(x, y), 2.0, 1e-12);
}

TEST(VarianceReductionTests, RejectsConstantControlForOptimalBeta) {
    EXPECT_THROW(montecarlo::estimate_optimal_control_beta({1.0, 2.0}, {3.0, 3.0}),
                 std::invalid_argument);
}

TEST(VarianceReductionTests, CalculatesImportanceSamplingEstimate) {
    EXPECT_NEAR(
        montecarlo::estimate_importance_sampling(
            {2.0, 4.0},
            {1.0, 3.0}
        ),
        7.0,
        1e-12
    );
}

TEST(VarianceReductionTests, CalculatesImportanceWeights) {
    const auto weights = montecarlo::calculate_importance_weights({2.0, 3.0}, {1.0, 2.0});
    ASSERT_EQ(weights.size(), 2);
    EXPECT_DOUBLE_EQ(weights[0], 2.0);
    EXPECT_DOUBLE_EQ(weights[1], 1.5);
}

TEST(VarianceReductionTests, NormalisesImportanceWeights) {
    const auto weights = montecarlo::normalise_importance_weights({1.0, 3.0});
    ASSERT_EQ(weights.size(), 2);
    EXPECT_NEAR(weights[0], 0.25, 1e-12);
    EXPECT_NEAR(weights[1], 0.75, 1e-12);
}

TEST(VarianceReductionTests, CalculatesEffectiveSampleSize) {
    EXPECT_NEAR(montecarlo::effective_sample_size({1.0, 1.0, 1.0, 1.0}), 4.0, 1e-12);
    EXPECT_NEAR(montecarlo::effective_sample_size({1.0, 0.0, 0.0}), 1.0, 1e-12);
}

TEST(VarianceReductionTests, CalculatesMaximumNormalisedWeight) {
    EXPECT_NEAR(montecarlo::maximum_normalised_weight({1.0, 3.0}), 0.75, 1e-12);
}

TEST(VarianceReductionTests, RejectsInvalidImportanceWeights) {
    EXPECT_THROW(montecarlo::normalise_importance_weights({1.0, -1.0}), std::invalid_argument);
    EXPECT_THROW(montecarlo::normalise_importance_weights({0.0, 0.0}), std::invalid_argument);
    EXPECT_THROW(montecarlo::calculate_importance_weights({1.0}, {0.0}), std::invalid_argument);
}

TEST(VarianceReductionTests, GeneratesOneSampleInEachStratum) {
    const auto values = montecarlo::stratified_samples(10, 42);
    ASSERT_EQ(values.size(), 10);
    std::vector<bool> occupied(10, false);
    for (double value : values) {
        ASSERT_GE(value, 0.0);
        ASSERT_LT(value, 1.0);
        occupied[static_cast<std::size_t>(value * 10.0)] = true;
    }
    for (bool stratum_occupied : occupied) EXPECT_TRUE(stratum_occupied);
}

TEST(VarianceReductionTests, StratifiedSamplingIsReproducible) {
    EXPECT_EQ(montecarlo::stratified_samples(50, 9), montecarlo::stratified_samples(50, 9));
}

TEST(VarianceReductionTests, CalculatesCommonRandomNumberDifferences) {
    EXPECT_EQ(montecarlo::common_random_number_differences({4.0, 8.0}, {1.0, 3.0}),
              (std::vector<double>{3.0, 5.0}));
    EXPECT_NEAR(montecarlo::estimate_common_random_number_difference({4.0, 8.0}, {1.0, 3.0}),
                4.0, 1e-12);
}

TEST(VarianceReductionTests, RejectsMismatchedPairedInputs) {
    EXPECT_THROW(montecarlo::common_random_number_differences({1.0}, {1.0, 2.0}),
                 std::invalid_argument);
}
