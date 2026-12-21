"""Tests for control variates algorithms."""

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "montecarlo/control_variates.hpp"

TEST(ControlVariateTests, CalculatesCorrectedEstimate) {
    const std::vector<double> values{
        10.0, 12.0, 14.0, 16.0
    };

    const std::vector<double> controls{
        2.0, 4.0, 6.0, 8.0
    };

    const double result = montecarlo::estimate_control_variate(
        values,
        controls,
        3.0,
        0.5
    );

    EXPECT_DOUBLE_EQ(result, 12.0);
}

TEST(ControlVariateTests, ZeroBetaReturnsOrdinaryMean) {
    const std::vector<double> values{2.0, 4.0, 6.0};
    const std::vector<double> controls{1.0, 2.0, 3.0};

    const double result = montecarlo::estimate_control_variate(
        values, controls, 10.0, 0.0
    );

    EXPECT_DOUBLE_EQ(result, 4.0);
}

TEST(ControlVariateTests, ReturnsKnownMeanWhenControlMatchesExactly) {
    const std::vector<double> values{10.0, 12.0, 14.0};
    const std::vector<double> controls{2.0, 4.0, 6.0};

    const double result = montecarlo::estimate_control_variate(
        values, controls, 4.0, 1.0
    );

    EXPECT_DOUBLE_EQ(result, 12.0);
}

TEST(ControlVariateTests, RejectsEmptyInput) {
    const std::vector<double> values;
    const std::vector<double> controls;

    EXPECT_THROW(
        montecarlo::estimate_control_variate(
            values, controls, 0.0, 1.0
        ),
        std::invalid_argument
    );
}

TEST(ControlVariateTests, RejectsMismatchedInputSizes) {
    const std::vector<double> values{1.0, 2.0};
    const std::vector<double> controls{1.0};

    EXPECT_THROW(
        montecarlo::estimate_control_variate(
            values, controls, 0.0, 1.0
        ),
        std::invalid_argument
    );
}

TEST(ControlVariateTests, RejectsNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const std::vector<double> values{1.0, nan};
    const std::vector<double> controls{2.0, 3.0};

    EXPECT_THROW(
        montecarlo::estimate_control_variate(
            values, controls, 2.0, 1.0
        ),
        std::invalid_argument
    );
}

TEST(ControlVariateTests, RejectsNonFiniteControlMean) {
    const double infinity =
        std::numeric_limits<double>::infinity();

    const std::vector<double> values{1.0, 2.0};
    const std::vector<double> controls{2.0, 3.0};

    EXPECT_THROW(
        montecarlo::estimate_control_variate(
            values, controls, infinity, 1.0
        ),
        std::invalid_argument
    );
}

TEST(ControlVariateTests, RejectsNonFiniteBeta) {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const std::vector<double> values{1.0, 2.0};
    const std::vector<double> controls{2.0, 3.0};

    EXPECT_THROW(
        montecarlo::estimate_control_variate(
            values, controls, 2.0, nan
        ),
        std::invalid_argument
    );
}
