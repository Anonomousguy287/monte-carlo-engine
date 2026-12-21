"""Tests for random file methods."""

#include "montecarlo/random.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

using namespace montecarlo;

TEST(RandomNumberGenerator, SameSeedProducesSameSequence) {
    RandomNumberGenerator first(42);
    RandomNumberGenerator second(42);

    EXPECT_EQ(first.uniform_samples(1000), second.uniform_samples(1000));
}

TEST(RandomNumberGenerator, DifferentSeedsProduceDifferentSequences) {
    RandomNumberGenerator first(42);
    RandomNumberGenerator second(43);

    EXPECT_NE(first.uniform_samples(100), second.uniform_samples(100));
}

TEST(RandomNumberGenerator, UniformSamplesStayWithinBounds) {
    RandomNumberGenerator generator(42);

    const auto samples = generator.uniform_samples(10000);

    ASSERT_EQ(samples.size(), 10000);

    for (double value : samples) {
        EXPECT_GE(value, 0.0);
        EXPECT_LT(value, 1.0);
    }
}

TEST(RandomNumberGenerator, UniformSamplesCanBeEmpty) {
    RandomNumberGenerator generator(42);

    EXPECT_TRUE(generator.uniform_samples(0).empty());
}

TEST(RandomNumberGenerator, UniformSupportsCustomBounds) {
    RandomNumberGenerator generator(42);

    for (int i = 0; i < 1000; ++i) {
        const double value = generator.uniform(-5.0, 10.0);

        EXPECT_GE(value, -5.0);
        EXPECT_LT(value, 10.0);
    }
}

TEST(RandomNumberGenerator, UniformRejectsInvalidBounds) {
    RandomNumberGenerator generator(42);

    EXPECT_THROW(generator.uniform(5.0, 1.0), std::invalid_argument);
    EXPECT_THROW(
        generator.uniform(0.0, std::numeric_limits<double>::infinity()),
        std::invalid_argument
    );
}

TEST(RandomNumberGenerator, UniformSupportsEqualBounds) {
    RandomNumberGenerator generator(42);

    EXPECT_DOUBLE_EQ(generator.uniform(5.0, 5.0), 5.0);
}

TEST(RandomNumberGenerator, UniformRejectsOverflowingRange) {
    RandomNumberGenerator generator(42);

    EXPECT_THROW(
        generator.uniform(-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()),
        std::invalid_argument
    );
}

TEST(RandomNumberGenerator, UniformIntegerUsesInclusiveBounds) {
    RandomNumberGenerator generator(42);

    for (int i = 0; i < 10000; ++i) {
        const auto value = generator.uniform_integer(2, 5);

        EXPECT_GE(value, 2);
        EXPECT_LE(value, 5);
    }
}

TEST(RandomNumberGenerator, UniformIntegerSamplesHaveCorrectSize) {
    RandomNumberGenerator generator(42);

    const auto samples = generator.uniform_integer_samples(500, 1, 6);

    ASSERT_EQ(samples.size(), 500);

    for (const auto value : samples) {
        EXPECT_GE(value, 1);
        EXPECT_LE(value, 6);
    }
}

TEST(RandomNumberGenerator, UniformIntegerRejectsInvalidBounds) {
    RandomNumberGenerator generator(42);

    EXPECT_THROW(
        generator.uniform_integer(10, 1),
        std::invalid_argument
    );
}

TEST(RandomNumberGenerator, SamplingWithoutReplacementProducesUniqueIndices) {
    RandomNumberGenerator generator(42);

    const auto samples = generator.sample_indices(100, 30);

    ASSERT_EQ(samples.size(), 30);

    std::set<std::size_t> unique_samples(
        samples.begin(),
        samples.end()
    );

    EXPECT_EQ(unique_samples.size(), samples.size());

    for (const auto index : samples) {
        EXPECT_LT(index, 100);
    }
}

TEST(RandomNumberGenerator, SamplingCanReturnEntirePopulation) {
    RandomNumberGenerator generator(42);

    const auto samples = generator.sample_indices(10, 10);

    ASSERT_EQ(samples.size(), 10);

    std::set<std::size_t> unique_samples(
        samples.begin(),
        samples.end()
    );

    EXPECT_EQ(unique_samples.size(), 10);
}

TEST(RandomNumberGenerator, SamplingCanReturnEmptySample) {
    RandomNumberGenerator generator(42);

    EXPECT_TRUE(generator.sample_indices(10, 0).empty());
}

TEST(RandomNumberGenerator, SamplingRejectsOversizedSample) {
    RandomNumberGenerator generator(42);

    EXPECT_THROW(
        generator.sample_indices(5, 6),
        std::invalid_argument
    );
}

TEST(RandomNumberGenerator, PermutationContainsEveryIndex) {
    RandomNumberGenerator generator(42);

    const auto values = generator.permutation(100);

    ASSERT_EQ(values.size(), 100);

    std::set<std::size_t> unique_values(
        values.begin(),
        values.end()
    );

    EXPECT_EQ(unique_values.size(), 100);

    for (std::size_t i = 0; i < 100; ++i) {
        EXPECT_TRUE(unique_values.count(i) == 1);
    }
}

TEST(RandomNumberGenerator, PermutationIsReproducible) {
    RandomNumberGenerator first(42);
    RandomNumberGenerator second(42);

    EXPECT_EQ(first.permutation(100), second.permutation(100));
}

TEST(RandomNumberGenerator, PermutationSupportsEmptyInput) {
    RandomNumberGenerator generator(42);

    EXPECT_TRUE(generator.permutation(0).empty());
}

TEST(RandomNumberGenerator, ShuffleIsReproducible) {
    RandomNumberGenerator first(42);
    RandomNumberGenerator second(42);

    std::vector<int> first_values(100);
    std::vector<int> second_values(100);

    for (int i = 0; i < 100; ++i) {
        first_values[i] = i;
        second_values[i] = i;
    }

    first.shuffle(first_values);
    second.shuffle(second_values);

    EXPECT_EQ(first_values, second_values);
}

TEST(RandomNumberGenerator, ShufflePreservesElements) {
    RandomNumberGenerator generator(42);

    std::vector<int> values{1, 2, 3, 4, 5};

    generator.shuffle(values);

    std::sort(values.begin(), values.end());

    EXPECT_EQ(values, (std::vector<int>{1, 2, 3, 4, 5}));
}

TEST(RandomNumberGenerator, StateCanBeSavedAndRestored) {
    RandomNumberGenerator generator(42);

    generator.uniform_samples(100);

    const std::string state = generator.save_state();

    const auto expected = generator.uniform_samples(100);

    generator.restore_state(state);

    const auto actual = generator.uniform_samples(100);

    EXPECT_EQ(actual, expected);
}

TEST(RandomNumberGenerator, RestoringStateRestoresSeed) {
    RandomNumberGenerator first(42);
    RandomNumberGenerator second(99);

    const std::string state = first.save_state();

    second.restore_state(state);

    EXPECT_EQ(second.seed(), 42);
}

TEST(RandomNumberGenerator, InvalidStateIsRejected) {
    RandomNumberGenerator generator(42);

    EXPECT_THROW(
        generator.restore_state("invalid state"),
        std::invalid_argument
    );
}

TEST(RandomNumberGenerator, StateRejectsTrailingData) {
    RandomNumberGenerator generator(42);

    const std::string state = generator.save_state();

    EXPECT_THROW(
        generator.restore_state(state + " unexpected"),
        std::invalid_argument
    );
}

TEST(RandomNumberGenerator, ReseedingRestoresInitialSequence) {
    RandomNumberGenerator generator(42);

    const auto expected = generator.uniform_samples(100);

    generator.reseed(99);
    generator.uniform_samples(100);

    generator.reseed(42);

    EXPECT_EQ(generator.uniform_samples(100), expected);
}

TEST(RandomNumberGenerator, SupportsStandardLibraryDistributions) {
    RandomNumberGenerator generator(42);

    std::normal_distribution<double> distribution(0.0, 1.0);

    const double value = distribution(generator);

    EXPECT_TRUE(std::isfinite(value));
}

TEST(RandomStreamManager, SameMasterSeedProducesSameStreamSeeds) {
    RandomStreamManager first(1234);
    RandomStreamManager second(1234);

    for (std::uint64_t stream_id = 0; stream_id < 10; ++stream_id) {
        EXPECT_EQ(
            first.seed_for(stream_id),
            second.seed_for(stream_id)
        );
    }
}

TEST(RandomStreamManager, DifferentStreamIdsProduceDifferentSeeds) {
    RandomStreamManager manager(1234);

    EXPECT_NE(manager.seed_for(0), manager.seed_for(1));
    EXPECT_NE(manager.seed_for(1), manager.seed_for(2));
}

TEST(RandomStreamManager, StreamsAreReproducible) {
    RandomStreamManager first(1234);
    RandomStreamManager second(1234);

    auto first_stream = first.create_stream(5);
    auto second_stream = second.create_stream(5);

    EXPECT_EQ(
        first_stream.uniform_samples(100),
        second_stream.uniform_samples(100)
    );
}

TEST(RandomStreamManager, CreateStreamsReturnsRequestedCount) {
    RandomStreamManager manager(1234);

    const auto streams = manager.create_streams(8);

    EXPECT_EQ(streams.size(), 8);
}

TEST(RandomStreamManager, CreateStreamsMatchesIndividualStreams) {
    RandomStreamManager manager(1234);

    auto streams = manager.create_streams(5);

    for (std::size_t i = 0; i < streams.size(); ++i) {
        auto individual_stream = manager.create_stream(i);

        EXPECT_EQ(
            streams[i].uniform_samples(100),
            individual_stream.uniform_samples(100)
        );
    }
}

TEST(RandomNumberGenerator, OriginalFreeFunctionRemainsCompatible) {
    const auto first = uniform_samples(100, 42);
    const auto second = uniform_samples(100, 42);

    EXPECT_EQ(first, second);
}
