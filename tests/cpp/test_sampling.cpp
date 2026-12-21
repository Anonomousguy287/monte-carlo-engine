"""Tests for sampling methods."""

#include "montecarlo/sampling.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace montecarlo;

TEST(SamplingTests, GeneratesRequestedNumberOfUniformSamples) {
    const auto values = uniform_samples(100, -2.0, 5.0, 42);

    ASSERT_EQ(values.size(), 100);

    for (double value : values) {
        EXPECT_GE(value, -2.0);
        EXPECT_LT(value, 5.0);
    }
}

TEST(SamplingTests, UniformSamplesAreReproducible) {
    EXPECT_EQ(
        uniform_samples(100, 0.0, 1.0, 42),
        uniform_samples(100, 0.0, 1.0, 42)
    );
}

TEST(SamplingTests, UniformSamplingSupportsEqualBounds) {
    const auto values = uniform_samples(10, 5.0, 5.0, 42);

    for (double value : values) {
        EXPECT_DOUBLE_EQ(value, 5.0);
    }
}

TEST(SamplingTests, UniformSamplingRejectsInvalidBounds) {
    EXPECT_THROW(
        uniform_samples(10, 5.0, 1.0, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        uniform_samples(
            10,
            -1.0e308,
            1.0e308,
            42
        ),
        std::invalid_argument
    );
}

TEST(SamplingTests, GeneratesRequestedNumberOfNormalSamples) {
    const auto values = normal_samples(100, 0.0, 1.0, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, NormalSamplesAreReproducible) {
    EXPECT_EQ(
        normal_samples(100, 0.0, 1.0, 42),
        normal_samples(100, 0.0, 1.0, 42)
    );
}

TEST(SamplingTests, NormalSamplesHaveApproximatelyCorrectMean) {
    const auto values = normal_samples(100000, 5.0, 2.0, 42);

    const double mean = std::accumulate(
        values.begin(),
        values.end(),
        0.0
    ) / static_cast<double>(values.size());

    EXPECT_NEAR(mean, 5.0, 0.05);
}

TEST(SamplingTests, NormalSamplesHaveApproximatelyCorrectVariance) {
    const auto values = normal_samples(100000, 0.0, 2.0, 42);

    const double mean = std::accumulate(
        values.begin(),
        values.end(),
        0.0
    ) / static_cast<double>(values.size());

    double squared_sum = 0.0;

    for (double value : values) {
        squared_sum += (value - mean) * (value - mean);
    }

    const double variance =
        squared_sum / static_cast<double>(values.size());

    EXPECT_NEAR(variance, 4.0, 0.15);
}

TEST(SamplingTests, ZeroStandardDeviationReturnsConstantMean) {
    const auto values = normal_samples(100, 5.0, 0.0, 42);

    ASSERT_EQ(values.size(), 100);

    for (double value : values) {
        EXPECT_DOUBLE_EQ(value, 5.0);
    }
}

TEST(SamplingTests, RejectsInvalidNormalParameters) {
    EXPECT_THROW(
        normal_samples(10, 0.0, -1.0, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        normal_samples(
            10,
            std::numeric_limits<double>::quiet_NaN(),
            1.0,
            42
        ),
        std::invalid_argument
    );
}

TEST(SamplingTests, GeneratesRequestedNumberOfExponentialSamples) {
    const auto values = exponential_samples(100, 2.0, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, ExponentialSamplesAreNonNegative) {
    const auto values = exponential_samples(1000, 2.0, 42);

    for (double value : values) {
        EXPECT_GE(value, 0.0);
    }
}

TEST(SamplingTests, ExponentialSamplesHaveApproximatelyCorrectMean) {
    const auto values = exponential_samples(100000, 2.0, 42);

    const double mean = std::accumulate(
        values.begin(),
        values.end(),
        0.0
    ) / static_cast<double>(values.size());

    EXPECT_NEAR(mean, 0.5, 0.02);
}

TEST(SamplingTests, RejectsInvalidExponentialRate) {
    EXPECT_THROW(
        exponential_samples(10, 0.0, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        exponential_samples(10, -1.0, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, GeneratesRequestedNumberOfBinomialSamples) {
    const auto values = binomial_samples(100, 10, 0.5, 42);

    EXPECT_EQ(values.size(), 100);

    for (auto value : values) {
        EXPECT_LE(value, 10);
    }
}

TEST(SamplingTests, RejectsInvalidBinomialProbability) {
    EXPECT_THROW(
        binomial_samples(10, 10, -0.1, 42),
        std::invalid_argument
    );

    EXPECT_THROW(
        binomial_samples(10, 10, 1.1, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, GeneratesRequestedNumberOfPoissonSamples) {
    const auto values = poisson_samples(100, 4.0, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, PoissonSamplesAreNonNegative) {
    const auto values = poisson_samples(1000, 4.0, 42);

    for (auto value : values) {
        EXPECT_GE(value, 0);
    }
}

TEST(SamplingTests, PoissonAllowsZeroRate) {
    const auto values = poisson_samples(100, 0.0, 42);

    ASSERT_EQ(values.size(), 100);

    for (auto value : values) {
        EXPECT_EQ(value, 0);
    }
}

TEST(SamplingTests, RejectsInvalidPoissonRate) {
    EXPECT_THROW(
        poisson_samples(10, -1.0, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, AllowsZeroSampleCount) {
    EXPECT_TRUE(uniform_samples(0, 0.0, 1.0, 42).empty());
    EXPECT_TRUE(normal_samples(0, 0.0, 1.0, 42).empty());
    EXPECT_TRUE(exponential_samples(0, 2.0, 42).empty());
    EXPECT_TRUE(binomial_samples(0, 10, 0.5, 42).empty());
    EXPECT_TRUE(poisson_samples(0, 4.0, 42).empty());
}

TEST(SamplingTests, InverseTransformSamplesUseSuppliedQuantile) {
    RandomNumberGenerator generator(42);

    const auto values = inverse_transform_samples(
        100,
        [](double probability) {
            return 2.0 * probability;
        },
        42
    );

    ASSERT_EQ(values.size(), 100);

    for (double value : values) {
        EXPECT_GE(value, 0.0);
        EXPECT_LT(value, 2.0);
    }

    EXPECT_NO_THROW(
        inverse_transform_sample(
            generator,
            [](double probability) {
                return probability;
            }
        )
    );
}

TEST(SamplingTests, InverseTransformRejectsEmptyFunction) {
    EXPECT_THROW(
        inverse_transform_samples(
            10,
            std::function<double(double)>(),
            42
        ),
        std::invalid_argument
    );
}

TEST(SamplingTests, SamplingWithoutReplacementReturnsUniqueElements) {
    RandomNumberGenerator generator(42);

    const std::vector<int> population{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10
    };

    const auto samples = sample_without_replacement(
        population,
        5,
        generator
    );

    ASSERT_EQ(samples.size(), 5);

    std::vector<int> sorted = samples;
    std::sort(sorted.begin(), sorted.end());

    EXPECT_EQ(
        std::unique(sorted.begin(), sorted.end()),
        sorted.end()
    );
}

TEST(SamplingTests, SamplingWithoutReplacementRejectsOversizedSample) {
    RandomNumberGenerator generator(42);

    const std::vector<int> population{1, 2, 3};

    EXPECT_THROW(
        sample_without_replacement(population, 4, generator),
        std::invalid_argument
    );
}

TEST(SamplingTests, BatchSamplingReturnsRequestedCount) {
    RandomNumberGenerator generator(42);

    const auto values = batch_samples(100, [&]() {
        return generator.uniform();
    });

    EXPECT_EQ(values.size(), 100);
}

TEST(SamplingTests, MultidimensionalSamplingReturnsCorrectShape) {
    const auto samples = multidimensional_uniform_samples(
        100,
        3,
        -1.0,
        1.0,
        42
    );

    ASSERT_EQ(samples.size(), 100);

    for (const auto& point : samples) {
        ASSERT_EQ(point.size(), 3);

        for (double coordinate : point) {
            EXPECT_GE(coordinate, -1.0);
            EXPECT_LT(coordinate, 1.0);
        }
    }
}

TEST(SamplingTests, MultidimensionalSamplingRejectsZeroDimensions) {
    EXPECT_THROW(
        multidimensional_uniform_samples(10, 0, 0.0, 1.0, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, RejectionSamplingReturnsSamplesInInterval) {
    const auto values = rejection_samples(
        100,
        0.0,
        1.0,
        2.0,
        [](double x) {
            return 2.0 * x;
        },
        42
    );

    ASSERT_EQ(values.size(), 100);

    for (double value : values) {
        EXPECT_GE(value, 0.0);
        EXPECT_LE(value, 1.0);
    }
}

TEST(SamplingTests, RejectionSamplingRejectsInvalidEnvelope) {
    EXPECT_THROW(
        rejection_samples(
            10,
            0.0,
            1.0,
            0.5,
            [](double) {
                return 1.0;
            },
            42
        ),
        std::invalid_argument
    );
}

TEST(SamplingTests, WeightedSamplingReturnsValidIndices) {
    const std::vector<double> weights{1.0, 2.0, 7.0};

    const auto indices = weighted_sample_indices(
        weights,
        100,
        42
    );

    ASSERT_EQ(indices.size(), 100);

    for (std::size_t index : indices) {
        EXPECT_LT(index, weights.size());
    }
}

TEST(SamplingTests, WeightedSamplingRejectsInvalidWeights) {
    EXPECT_THROW(
        weighted_sample_indices(
            std::vector<double>{1.0, -1.0, 2.0},
            10,
            42
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        weighted_sample_indices(
            std::vector<double>{0.0, 0.0, 0.0},
            10,
            42
        ),
        std::invalid_argument
    );
}

TEST(SamplingTests, StratifiedSamplingReturnsOneSamplePerStratum) {
    const auto values = stratified_samples(10, 0.0, 1.0, 42);

    ASSERT_EQ(values.size(), 10);

    for (std::size_t i = 0; i < values.size(); ++i) {
        const double lower = static_cast<double>(i) / 10.0;
        const double upper = static_cast<double>(i + 1) / 10.0;

        EXPECT_GE(values[i], lower);
        EXPECT_LE(values[i], upper);
    }
}

TEST(SamplingTests, MultivariateNormalReturnsCorrectShape) {
    const std::vector<double> mean{0.0, 0.0};

    const std::vector<std::vector<double>> covariance{
        {1.0, 0.5},
        {0.5, 1.0}
    };

    const auto samples = multivariate_normal_samples(
        100,
        mean,
        covariance,
        42
    );

    ASSERT_EQ(samples.size(), 100);

    for (const auto& sample : samples) {
        EXPECT_EQ(sample.size(), 2);
    }
}

TEST(SamplingTests, MultivariateNormalRejectsNonPositiveDefiniteMatrix) {
    const std::vector<double> mean{0.0, 0.0};

    const std::vector<std::vector<double>> covariance{
        {1.0, 2.0},
        {2.0, 1.0}
    };

    EXPECT_THROW(
        multivariate_normal_samples(10, mean, covariance, 42),
        std::invalid_argument
    );
}

TEST(SamplingTests, MultivariateNormalRejectsIncorrectDimensions) {
    const std::vector<double> mean{0.0, 0.0};

    const std::vector<std::vector<double>> covariance{
        {1.0}
    };

    EXPECT_THROW(
        multivariate_normal_samples(10, mean, covariance, 42),
        std::invalid_argument
    );
}