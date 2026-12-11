#include "montecarlo/convergence.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

TEST(Convergence, ProducesRequestedCheckpoints) {
    const auto history = montecarlo::convergence_history(
        {1.0, 2.0, 3.0, 4.0, 5.0},
        {2, 4, 5},
        1.96
    );

    ASSERT_EQ(history.size(), 3U);
    EXPECT_EQ(history[0].sample_size, 2U);
    EXPECT_EQ(history[1].sample_size, 4U);
    EXPECT_EQ(history[2].sample_size, 5U);
}

TEST(Convergence, CalculatesPrefixMean) {
    const auto history = montecarlo::convergence_history(
        {1.0, 2.0, 3.0, 4.0},
        {2, 4},
        1.96
    );

    ASSERT_EQ(history.size(), 2U);
    EXPECT_DOUBLE_EQ(history[0].estimate, 1.5);
    EXPECT_DOUBLE_EQ(history[1].estimate, 2.5);
}

TEST(Convergence, ConfidenceIntervalContainsEstimate) {
    const auto history = montecarlo::convergence_history(
        {1.0, 2.0, 3.0, 4.0},
        {4},
        1.96
    );

    ASSERT_EQ(history.size(), 1U);
    EXPECT_LE(history[0].confidence_lower, history[0].estimate);
    EXPECT_GE(history[0].confidence_upper, history[0].estimate);
    EXPECT_GT(history[0].standard_error, 0.0);
}

TEST(Convergence, RejectsTooFewObservations) {
    EXPECT_THROW(
        montecarlo::convergence_history({1.0}, {1}, 1.96),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsInvalidZScore) {
    EXPECT_THROW(
        montecarlo::convergence_history({1.0, 2.0}, {2}, 0.0),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsNonFiniteObservations) {
    EXPECT_THROW(
        montecarlo::convergence_history(
            {1.0, std::numeric_limits<double>::quiet_NaN()},
            {2},
            1.96
        ),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsUnsortedCheckpoints) {
    EXPECT_THROW(
        montecarlo::convergence_history(
            {1.0, 2.0, 3.0, 4.0},
            {3, 2},
            1.96
        ),
        std::invalid_argument
    );
}

TEST(Convergence, EstimatesInverseSquareRootRate) {
    const double rate = montecarlo::estimate_convergence_rate(
        {100.0, 400.0, 1600.0},
        {0.1, 0.05, 0.025}
    );

    EXPECT_NEAR(rate, 0.5, 1e-12);
}

TEST(Convergence, RejectsNonPositiveErrors) {
    EXPECT_THROW(
        montecarlo::estimate_convergence_rate(
            {10.0, 20.0},
            {0.1, 0.0}
        ),
        std::invalid_argument
    );
}

TEST(Convergence, RejectsRepeatedSampleSizes) {
    EXPECT_THROW(
        montecarlo::estimate_convergence_rate(
            {10.0, 10.0},
            {0.1, 0.05}
        ),
        std::invalid_argument
    );
}
