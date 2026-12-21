"""Tests for importance sampling algorithms."""

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "montecarlo/importance_sampling.hpp"

TEST(ImportanceSamplingTests, CalculatesWeightedEstimate) {
    const std::vector<double> values{2.0, 3.0, 4.0};
    const std::vector<double> weights{1.0, 2.0, 1.0};

    const double result =
        montecarlo::estimate_importance_sampling(values, weights);

    EXPECT_DOUBLE_EQ(result, 4.0);
}

TEST(ImportanceSamplingTests, EqualWeightsReturnOrdinaryMean) {
    const std::vector<double> values{2.0, 4.0, 6.0};
    const std::vector<double> weights{1.0, 1.0, 1.0};

    const double result =
        montecarlo::estimate_importance_sampling(values, weights);

    EXPECT_DOUBLE_EQ(result, 4.0);
}

TEST(ImportanceSamplingTests, AllowsZeroWeights) {
    const std::vector<double> values{10.0, 20.0, 30.0};
    const std::vector<double> weights{1.0, 0.0, 0.0};

    const double result =
        montecarlo::estimate_importance_sampling(values, weights);

    EXPECT_DOUBLE_EQ(result, 10.0 / 3.0);
}

TEST(ImportanceSamplingTests, AllowsZeroObservations) {
    const std::vector<double> values{0.0, 0.0, 0.0};
    const std::vector<double> weights{1.0, 2.0, 3.0};

    const double result =
        montecarlo::estimate_importance_sampling(values, weights);

    EXPECT_DOUBLE_EQ(result, 0.0);
}

TEST(ImportanceSamplingTests, RejectsEmptyInput) {
    const std::vector<double> values;
    const std::vector<double> weights;

    EXPECT_THROW(
        montecarlo::estimate_importance_sampling(values, weights),
        std::invalid_argument
    );
}

TEST(ImportanceSamplingTests, RejectsMismatchedInputSizes) {
    const std::vector<double> values{1.0, 2.0};
    const std::vector<double> weights{1.0};

    EXPECT_THROW(
        montecarlo::estimate_importance_sampling(values, weights),
        std::invalid_argument
    );
}

TEST(ImportanceSamplingTests, RejectsNegativeWeights) {
    const std::vector<double> values{1.0, 2.0};
    const std::vector<double> weights{1.0, -0.5};

    EXPECT_THROW(
        montecarlo::estimate_importance_sampling(values, weights),
        std::invalid_argument
    );
}

TEST(ImportanceSamplingTests, RejectsNonFiniteValues) {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const std::vector<double> values{1.0, nan};
    const std::vector<double> weights{1.0, 1.0};

    EXPECT_THROW(
        montecarlo::estimate_importance_sampling(values, weights),
        std::invalid_argument
    );
}

TEST(ImportanceSamplingTests, RejectsNonFiniteWeights) {
    const double infinity =
        std::numeric_limits<double>::infinity();

    const std::vector<double> values{1.0, 2.0};
    const std::vector<double> weights{1.0, infinity};

    EXPECT_THROW(
        montecarlo::estimate_importance_sampling(values, weights),
        std::invalid_argument
    );
}
