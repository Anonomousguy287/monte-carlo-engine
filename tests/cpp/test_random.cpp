#include <gtest/gtest.h>

#include "montecarlo/random.hpp"

TEST(RandomTests, GeneratesRequestedNumberOfSamples) {
    const auto values = montecarlo::uniform_samples(100, 42);

    EXPECT_EQ(values.size(), 100);
}

TEST(RandomTests, GeneratesValuesBetweenZeroAndOne) {
    const auto values = montecarlo::uniform_samples(1000, 42);

    for (double value : values) {
        EXPECT_GE(value, 0.0);
        EXPECT_LT(value, 1.0);
    }
}

TEST(RandomTests, SameSeedProducesSameSequence) {
    const auto first = montecarlo::uniform_samples(100, 42);
    const auto second = montecarlo::uniform_samples(100, 42);

    EXPECT_EQ(first, second);
}

TEST(RandomTests, DifferentSeedsProduceDifferentSequences) {
    const auto first = montecarlo::uniform_samples(100, 42);
    const auto second = montecarlo::uniform_samples(100, 123);

    EXPECT_NE(first, second);
}