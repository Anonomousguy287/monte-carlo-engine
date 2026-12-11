
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "montecarlo/sampling.hpp"

TEST(SamplingTests, GeneratesRequestedNumberOfNormalSamples) {
    const auto values = montecarlo::normal_samples(100, 0.0, 1.0, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, GeneratesRequestedNumberOfExponentialSamples) {
    const auto values = montecarlo::exponential_samples(100, 2.0, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, GeneratesRequestedNumberOfBinomialSamples) {
    const auto values = montecarlo::binomial_samples(100, 10, 0.5, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, GeneratesRequestedNumberOfPoissonSamples) {
    const auto values = montecarlo::poisson_samples(100, 4.0, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, NormalSamplesAreReproducible) {
    const auto first = montecarlo::normal_samples(100, 0.0, 1.0, 42);
    const auto second = montecarlo::normal_samples(100, 0.0, 1.0, 42);

    EXPECT_EQ(first, second);
}

TEST(SamplingTests, ExponentialSamplesAreNonNegative) {
    const auto values = montecarlo::exponential_samples(1000, 2.0, 42);

    for (double value : values) {
        EXPECT_GE(value, 0.0);
    }
}

TEST(SamplingTests, BinomialSamplesStayWithinTrialCount) {
    const auto values = montecarlo::binomial_samples(1000, 10, 0.5, 42);

    for (std::uint64_t value : values) {
        EXPECT_LE(value, 10);
    }
}

TEST(SamplingTests, PoissonSamplesAreNonNegative) {
    const auto values = montecarlo::poisson_samples(1000, 4.0, 42);

    for (std::uint64_t value : values) {
        EXPECT_GE(value, 0);
    }
}

TEST(SamplingTests, AllowsZeroSampleCount) {
    EXPECT_TRUE(montecarlo::normal_samples(0, 0.0, 1.0, 42).empty());
    EXPECT_TRUE(montecarlo::exponential_samples(0, 2.0, 42).empty());
    EXPECT_TRUE(montecarlo::binomial_samples(0, 10, 0.5, 42).empty());
    EXPECT_TRUE(montecarlo::poisson_samples(0, 4.0, 42).empty());
}

TEST(SamplingTests, RejectsInvalidNormalStandardDeviation) {
    EXPECT_THROW(
        montecarlo::normal_samples(10, 0.0, -1.0, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, RejectsInvalidExponentialRate) {
    EXPECT_THROW(
        montecarlo::exponential_samples(10, 0.0, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, RejectsInvalidBinomialProbability) {
    EXPECT_THROW(
        montecarlo::binomial_samples(10, 10, -0.1, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        montecarlo::binomial_samples(10, 10, 1.1, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, RejectsInvalidPoissonRate) {
    EXPECT_THROW(
        montecarlo::poisson_samples(10, -1.0, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, RejectsNonFiniteParameters) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        montecarlo::normal_samples(10, nan, 1.0, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        montecarlo::exponential_samples(10, infinity, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        montecarlo::binomial_samples(10, 10, nan, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        montecarlo::poisson_samples(10, nan, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, ZeroStandardDeviationReturnsConstantMean) {
    const auto values = montecarlo::normal_samples(100, 5.0, 0.0, 42);

    ASSERT_EQ(values.size(), 100);

    for (double value : values) {
        EXPECT_DOUBLE_EQ(value, 5.0);
    }
}