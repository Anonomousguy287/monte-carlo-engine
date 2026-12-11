
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "montecarlo/variance_reduction.hpp"

TEST(VarianceReductionTests, GeneratesRequestedNumberOfPairs) {
    const auto values = montecarlo::antithetic_samples(100, 42);

    EXPECT_EQ(values.size(), 200);
}

TEST(VarianceReductionTests, GeneratesValuesWithinUnitInterval) {
    const auto values = montecarlo::antithetic_samples(1000, 42);

    for (double value : values) {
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
    const auto first = montecarlo::antithetic_samples(100, 42);
    const auto second = montecarlo::antithetic_samples(100, 42);

    EXPECT_EQ(first, second);
}

TEST(VarianceReductionTests, DifferentSeedsProduceDifferentSequences) {
    const auto first = montecarlo::antithetic_samples(100, 42);
    const auto second = montecarlo::antithetic_samples(100, 123);

    EXPECT_NE(first, second);
}

TEST(VarianceReductionTests, AllowsZeroPairs) {
    const auto values = montecarlo::antithetic_samples(0, 42);

    EXPECT_TRUE(values.empty());
}

TEST(VarianceReductionTests, CalculatesMeanOfAntitheticPairs) {
    const std::vector<double> values{
        0.2, 0.8,
        0.1, 0.9,
        0.3, 0.7
    };

    EXPECT_NEAR(
        montecarlo::estimate_mean_antithetic(values),
        0.5,
        1e-12
    );
}

TEST(VarianceReductionTests, RejectsEmptyInput) {
    const std::vector<double> values;

    EXPECT_THROW(
        montecarlo::estimate_mean_antithetic(values),
        std::invalid_argument
    );
}

TEST(VarianceReductionTests, RejectsIncompletePairs) {
    const std::vector<double> values{0.2, 0.8, 0.4};

    EXPECT_THROW(
        montecarlo::estimate_mean_antithetic(values),
        std::invalid_argument
    );
}

TEST(VarianceReductionTests, RejectsNonFiniteValues) {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const std::vector<double> values{
        0.2, nan
    };

    EXPECT_THROW(
        montecarlo::estimate_mean_antithetic(values),
        std::invalid_argument
    );
}
