"""Tests for random walks."""

#include "montecarlo/random_walks.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace montecarlo {
namespace {

constexpr double tolerance = 1e-10;

TEST(RandomWalkTests, OneDimensionalWalkHasCorrectNumberOfPositions) {
    const auto path = simulate_random_walk_1d(100, 42);

    ASSERT_EQ(path.size(), 101);
    EXPECT_DOUBLE_EQ(path.front(), 0.0);
}

TEST(RandomWalkTests, OneDimensionalWalkIsReproducible) {
    const auto first = simulate_random_walk_1d(100, 1234);
    const auto second = simulate_random_walk_1d(100, 1234);

    EXPECT_EQ(first, second);
}

TEST(RandomWalkTests, DifferentSeedsProduceDifferentWalks) {
    const auto first = simulate_random_walk_1d(100, 1234);
    const auto second = simulate_random_walk_1d(100, 5678);

    EXPECT_NE(first, second);
}

TEST(RandomWalkTests, WalkUsesConfiguredInitialPosition) {
    RandomWalkOptions options;
    options.initial_position = 15.0;

    const auto path = simulate_random_walk_1d(20, 42, options);

    EXPECT_DOUBLE_EQ(path.front(), 15.0);
}

TEST(RandomWalkTests, WalkUsesConfiguredStepSize) {
    RandomWalkOptions options;
    options.step_size = 2.5;

    const auto path = simulate_random_walk_1d(20, 42, options);

    ASSERT_EQ(path.size(), 21);

    for (std::size_t i = 1; i < path.size(); ++i) {
        const double difference = std::abs(path[i] - path[i - 1]);
        EXPECT_NEAR(difference, 2.5, tolerance);
    }
}

TEST(RandomWalkTests, BiasedWalkMovesOnlyUpwardsWhenProbabilityIsOne) {
    RandomWalkOptions options;
    options.initial_position = 0.0;
    options.step_size = 1.0;
    options.probability_up = 1.0;

    const auto path = simulate_random_walk_1d(10, 42, options);

    for (std::size_t i = 0; i < path.size(); ++i) {
        EXPECT_DOUBLE_EQ(path[i], static_cast<double>(i));
    }
}

TEST(RandomWalkTests, BiasedWalkMovesOnlyDownwardsWhenProbabilityIsZero) {
    RandomWalkOptions options;
    options.initial_position = 0.0;
    options.step_size = 1.0;
    options.probability_up = 0.0;

    const auto path = simulate_random_walk_1d(10, 42, options);

    for (std::size_t i = 0; i < path.size(); ++i) {
        EXPECT_DOUBLE_EQ(path[i], -static_cast<double>(i));
    }
}

TEST(RandomWalkTests, OneDimensionalWalkRejectsZeroSteps) {
    EXPECT_THROW(
        simulate_random_walk_1d(0, 42),
        std::invalid_argument
    );
}

TEST(RandomWalkTests, OneDimensionalWalkRejectsInvalidProbability) {
    RandomWalkOptions options;
    options.probability_up = 1.5;

    EXPECT_THROW(
        simulate_random_walk_1d(10, 42, options),
        std::invalid_argument
    );
}

TEST(RandomWalkTests, OneDimensionalWalkRejectsNegativeStepSize) {
    RandomWalkOptions options;
    options.step_size = -1.0;

    EXPECT_THROW(
        simulate_random_walk_1d(10, 42, options),
        std::invalid_argument
    );
}

TEST(RandomWalkTests, OneDimensionalWalkRejectsNonFiniteInitialPosition) {
    RandomWalkOptions options;
    options.initial_position = std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        simulate_random_walk_1d(10, 42, options),
        std::invalid_argument
    );
}

TEST(MultidimensionalRandomWalkTests, WalkHasCorrectDimensions) {
    const auto path = simulate_random_walk_multidimensional(
        50, 3, 42
    );

    ASSERT_EQ(path.size(), 51);

    for (const auto& position : path) {
        EXPECT_EQ(position.size(), 3);
    }
}

TEST(MultidimensionalRandomWalkTests, WalkUsesInitialPosition) {
    const auto path = simulate_random_walk_multidimensional(
        10, 4, 42, 5.0
    );

    ASSERT_EQ(path.size(), 11);

    for (double coordinate : path.front()) {
        EXPECT_DOUBLE_EQ(coordinate, 5.0);
    }
}

TEST(MultidimensionalRandomWalkTests, WalkIsReproducible) {
    const auto first = simulate_random_walk_multidimensional(
        50, 3, 1234
    );

    const auto second = simulate_random_walk_multidimensional(
        50, 3, 1234
    );

    EXPECT_EQ(first, second);
}

TEST(MultidimensionalRandomWalkTests, EachCoordinateChangesByConfiguredStepSize) {
    const double step_size = 2.0;

    const auto path = simulate_random_walk_multidimensional(
        20, 5, 42, 0.0, step_size
    );

    for (std::size_t step = 1; step < path.size(); ++step) {
        for (std::size_t dimension = 0;
             dimension < path[step].size();
             ++dimension) {
            const double difference = std::abs(
                path[step][dimension] - path[step - 1][dimension]
            );

            EXPECT_NEAR(difference, step_size, tolerance);
        }
    }
}

TEST(MultidimensionalRandomWalkTests, RejectsZeroDimensions) {
    EXPECT_THROW(
        simulate_random_walk_multidimensional(10, 0, 42),
        std::invalid_argument
    );
}

TEST(MultidimensionalRandomWalkTests, RejectsZeroSteps) {
    EXPECT_THROW(
        simulate_random_walk_multidimensional(0, 3, 42),
        std::invalid_argument
    );
}

TEST(MultidimensionalRandomWalkTests, RejectsNegativeStepSize) {
    EXPECT_THROW(
        simulate_random_walk_multidimensional(10, 3, 42, 0.0, -1.0),
        std::invalid_argument
    );
}

TEST(RandomWalkBatchTests, OneDimensionalBatchHasCorrectPathCount) {
    const auto paths = simulate_random_walk_1d_batch(
        20, 100, 42
    );

    ASSERT_EQ(paths.size(), 20);

    for (const auto& path : paths) {
        EXPECT_EQ(path.size(), 101);
    }
}

TEST(RandomWalkBatchTests, OneDimensionalBatchIsReproducible) {
    const auto first = simulate_random_walk_1d_batch(
        10, 50, 1234
    );

    const auto second = simulate_random_walk_1d_batch(
        10, 50, 1234
    );

    EXPECT_EQ(first, second);
}

TEST(RandomWalkBatchTests, DifferentPathsUseDifferentRandomStreams) {
    const auto paths = simulate_random_walk_1d_batch(
        5, 100, 42
    );

    ASSERT_EQ(paths.size(), 5);

    EXPECT_NE(paths[0], paths[1]);
    EXPECT_NE(paths[1], paths[2]);
}

TEST(RandomWalkBatchTests, RejectsZeroPathCount) {
    EXPECT_THROW(
        simulate_random_walk_1d_batch(0, 100, 42),
        std::invalid_argument
    );
}

TEST(MultidimensionalRandomWalkBatchTests, BatchHasCorrectShape) {
    const auto paths = simulate_random_walk_multidimensional_batch(
        8, 20, 3, 42
    );

    ASSERT_EQ(paths.size(), 8);

    for (const auto& path : paths) {
        ASSERT_EQ(path.size(), 21);

        for (const auto& position : path) {
            EXPECT_EQ(position.size(), 3);
        }
    }
}

TEST(BrownianMotionTests, BrownianPathHasCorrectNumberOfValues) {
    const auto path = simulate_brownian_motion(100, 42);

    EXPECT_EQ(path.times.size(), 101);
    EXPECT_EQ(path.values.size(), 101);
}

TEST(BrownianMotionTests, BrownianPathStartsAtConfiguredValue) {
    BrownianOptions options;
    options.initial_value = 12.5;

    const auto path = simulate_brownian_motion(100, 42, options);

    EXPECT_DOUBLE_EQ(path.values.front(), 12.5);
}

TEST(BrownianMotionTests, BrownianTimeGridHasCorrectDuration) {
    BrownianOptions options;
    options.duration = 2.0;

    const auto path = simulate_brownian_motion(100, 42, options);

    EXPECT_DOUBLE_EQ(path.times.front(), 0.0);
    EXPECT_DOUBLE_EQ(path.times.back(), 2.0);
}

TEST(BrownianMotionTests, BrownianTimeGridIsEquallySpaced) {
    BrownianOptions options;
    options.duration = 2.0;

    const auto path = simulate_brownian_motion(100, 42, options);

    const double expected_step = 2.0 / 100.0;

    for (std::size_t i = 1; i < path.times.size(); ++i) {
        EXPECT_NEAR(
            path.times[i] - path.times[i - 1],
            expected_step,
            tolerance
        );
    }
}

TEST(BrownianMotionTests, BrownianMotionIsReproducible) {
    const auto first = simulate_brownian_motion(100, 1234);
    const auto second = simulate_brownian_motion(100, 1234);

    EXPECT_EQ(first.values, second.values);
    EXPECT_EQ(first.times, second.times);
}

TEST(BrownianMotionTests, ZeroDurationProducesConstantPath) {
    BrownianOptions options;
    options.initial_value = 7.0;
    options.duration = 0.0;

    const auto path = simulate_brownian_motion(20, 42, options);

    for (double value : path.values) {
        EXPECT_DOUBLE_EQ(value, 7.0);
    }
}

TEST(BrownianMotionTests, RejectsZeroSteps) {
    EXPECT_THROW(
        simulate_brownian_motion(0, 42),
        std::invalid_argument
    );
}

TEST(BrownianMotionTests, RejectsNegativeDuration) {
    BrownianOptions options;
    options.duration = -1.0;

    EXPECT_THROW(
        simulate_brownian_motion(10, 42, options),
        std::invalid_argument
    );
}

TEST(BrownianMotionBatchTests, BatchHasCorrectNumberOfPaths) {
    const auto paths = simulate_brownian_motion_batch(
        10, 50, 42
    );

    ASSERT_EQ(paths.size(), 10);

    for (const auto& path : paths) {
        EXPECT_EQ(path.values.size(), 51);
        EXPECT_EQ(path.times.size(), 51);
    }
}

TEST(BrownianMotionBatchTests, BatchIsReproducible) {
    const auto first = simulate_brownian_motion_batch(
        5, 50, 1234
    );

    const auto second = simulate_brownian_motion_batch(
        5, 50, 1234
    );

    ASSERT_EQ(first.size(), second.size());

    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].values, second[i].values);
    }
}

TEST(BrownianMotionBatchTests, FinalValueHasApproximatelyCorrectVariance) {
    BrownianOptions options;
    options.initial_value = 0.0;
    options.duration = 1.0;

    const auto paths = simulate_brownian_motion_batch(
        3000, 100, 98765, options
    );

    std::vector<double> final_values;
    final_values.reserve(paths.size());

    for (const auto& path : paths) {
        final_values.push_back(path.values.back());
    }

    const double mean = std::accumulate(
        final_values.begin(), final_values.end(), 0.0
    ) / static_cast<double>(final_values.size());

    double squared_error_sum = 0.0;

    for (double value : final_values) {
        const double difference = value - mean;
        squared_error_sum += difference * difference;
    }

    const double sample_variance = squared_error_sum /
        static_cast<double>(final_values.size() - 1);

    EXPECT_NEAR(mean, 0.0, 0.08);
    EXPECT_NEAR(sample_variance, 1.0, 0.10);
}

TEST(GeometricBrownianMotionTests, PathHasCorrectNumberOfValues) {
    const auto path = simulate_geometric_brownian_motion(100, 42);

    EXPECT_EQ(path.times.size(), 101);
    EXPECT_EQ(path.values.size(), 101);
}

TEST(GeometricBrownianMotionTests, PathStartsAtConfiguredValue) {
    GeometricBrownianOptions options;
    options.initial_value = 50.0;

    const auto path = simulate_geometric_brownian_motion(
        100, 42, options
    );

    EXPECT_DOUBLE_EQ(path.values.front(), 50.0);
}

TEST(GeometricBrownianMotionTests, ValuesRemainPositive) {
    const auto path = simulate_geometric_brownian_motion(1000, 42);

    for (double value : path.values) {
        EXPECT_GT(value, 0.0);
        EXPECT_TRUE(std::isfinite(value));
    }
}

TEST(GeometricBrownianMotionTests, ZeroVolatilityFollowsDeterministicSolution) {
    GeometricBrownianOptions options;
    options.initial_value = 100.0;
    options.drift = 0.05;
    options.volatility = 0.0;
    options.duration = 2.0;

    const auto path = simulate_geometric_brownian_motion(
        100, 42, options
    );

    const double expected = 100.0 * std::exp(0.05 * 2.0);

    EXPECT_NEAR(path.values.back(), expected, 1e-10);
}

TEST(GeometricBrownianMotionTests, ZeroDriftAndVolatilityProducesConstantPath) {
    GeometricBrownianOptions options;
    options.initial_value = 25.0;
    options.drift = 0.0;
    options.volatility = 0.0;

    const auto path = simulate_geometric_brownian_motion(
        100, 42, options
    );

    for (double value : path.values) {
        EXPECT_DOUBLE_EQ(value, 25.0);
    }
}

TEST(GeometricBrownianMotionTests, IsReproducible) {
    const auto first = simulate_geometric_brownian_motion(100, 1234);
    const auto second = simulate_geometric_brownian_motion(100, 1234);

    EXPECT_EQ(first.values, second.values);
}

TEST(GeometricBrownianMotionTests, RejectsNonPositiveInitialValue) {
    GeometricBrownianOptions options;
    options.initial_value = 0.0;

    EXPECT_THROW(
        simulate_geometric_brownian_motion(10, 42, options),
        std::invalid_argument
    );
}

TEST(GeometricBrownianMotionTests, RejectsNegativeVolatility) {
    GeometricBrownianOptions options;
    options.volatility = -0.1;

    EXPECT_THROW(
        simulate_geometric_brownian_motion(10, 42, options),
        std::invalid_argument
    );
}

TEST(GeometricBrownianMotionTests, RejectsNegativeDuration) {
    GeometricBrownianOptions options;
    options.duration = -1.0;

    EXPECT_THROW(
        simulate_geometric_brownian_motion(10, 42, options),
        std::invalid_argument
    );
}

TEST(GeometricBrownianMotionBatchTests, BatchHasCorrectShape) {
    const auto paths = simulate_geometric_brownian_motion_batch(
        10, 50, 42
    );

    ASSERT_EQ(paths.size(), 10);

    for (const auto& path : paths) {
        EXPECT_EQ(path.values.size(), 51);
        EXPECT_EQ(path.times.size(), 51);
    }
}

TEST(GeometricBrownianMotionBatchTests, BatchIsReproducible) {
    const auto first = simulate_geometric_brownian_motion_batch(
        5, 50, 1234
    );

    const auto second = simulate_geometric_brownian_motion_batch(
        5, 50, 1234
    );

    ASSERT_EQ(first.size(), second.size());

    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].values, second[i].values);
    }
}

TEST(EulerMaruyamaTests, PathHasCorrectNumberOfValues) {
    const auto drift = [](double, double) {
        return 1.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    const auto path = simulate_sde_euler_maruyama(
        100, 42, 0.0, 1.0, drift, diffusion
    );

    EXPECT_EQ(path.times.size(), 101);
    EXPECT_EQ(path.values.size(), 101);
}

TEST(EulerMaruyamaTests, DeterministicDriftProducesExpectedSolution) {
    const auto drift = [](double, double) {
        return 2.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    const auto path = simulate_sde_euler_maruyama(
        100, 42, 3.0, 2.0, drift, diffusion
    );

    EXPECT_NEAR(path.values.back(), 7.0, tolerance);
}

TEST(EulerMaruyamaTests, ZeroDriftAndDiffusionProducesConstantPath) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    const auto path = simulate_sde_euler_maruyama(
        100, 42, 12.0, 1.0, drift, diffusion
    );

    for (double value : path.values) {
        EXPECT_DOUBLE_EQ(value, 12.0);
    }
}

TEST(EulerMaruyamaTests, ConstantDriftAndDiffusionAreReproducible) {
    const auto drift = [](double, double) {
        return 0.5;
    };

    const auto diffusion = [](double, double) {
        return 0.2;
    };

    const auto first = simulate_sde_euler_maruyama(
        100, 1234, 1.0, 1.0, drift, diffusion
    );

    const auto second = simulate_sde_euler_maruyama(
        100, 1234, 1.0, 1.0, drift, diffusion
    );

    EXPECT_EQ(first.values, second.values);
}

TEST(EulerMaruyamaTests, RejectsEmptyDriftCallback) {
    DriftFunction drift;
    const auto diffusion = [](double, double) {
        return 0.0;
    };

    EXPECT_THROW(
        simulate_sde_euler_maruyama(
            10, 42, 0.0, 1.0, drift, diffusion
        ),
        std::invalid_argument
    );
}

TEST(EulerMaruyamaTests, RejectsEmptyDiffusionCallback) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    DiffusionFunction diffusion;

    EXPECT_THROW(
        simulate_sde_euler_maruyama(
            10, 42, 0.0, 1.0, drift, diffusion
        ),
        std::invalid_argument
    );
}

TEST(EulerMaruyamaTests, RejectsNonFiniteCallbackResult) {
    const auto drift = [](double, double) {
        return std::numeric_limits<double>::infinity();
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    EXPECT_THROW(
        simulate_sde_euler_maruyama(
            10, 42, 0.0, 1.0, drift, diffusion
        ),
        std::invalid_argument
    );
}

TEST(EulerMaruyamaTests, RejectsZeroSteps) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    EXPECT_THROW(
        simulate_sde_euler_maruyama(
            0, 42, 0.0, 1.0, drift, diffusion
        ),
        std::invalid_argument
    );
}

TEST(MilsteinTests, PathHasCorrectNumberOfValues) {
    const auto drift = [](double, double) {
        return 1.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    const auto derivative = [](double, double) {
        return 0.0;
    };

    const auto path = simulate_sde_milstein(
        100, 42, 0.0, 1.0, drift, diffusion, derivative
    );

    EXPECT_EQ(path.times.size(), 101);
    EXPECT_EQ(path.values.size(), 101);
}

TEST(MilsteinTests, DeterministicDriftProducesExpectedSolution) {
    const auto drift = [](double, double) {
        return 2.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    const auto derivative = [](double, double) {
        return 0.0;
    };

    const auto path = simulate_sde_milstein(
        100, 42, 3.0, 2.0, drift, diffusion, derivative
    );

    EXPECT_NEAR(path.values.back(), 7.0, tolerance);
}

TEST(MilsteinTests, ConstantDiffusionHasZeroDiffusionDerivativeCorrection) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    const auto diffusion = [](double, double) {
        return 0.5;
    };

    const auto derivative = [](double, double) {
        return 0.0;
    };

    const auto first = simulate_sde_milstein(
        100, 1234, 1.0, 1.0, drift, diffusion, derivative
    );

    const auto second = simulate_sde_euler_maruyama(
        100, 1234, 1.0, 1.0, drift, diffusion
    );

    EXPECT_EQ(first.values, second.values);
}

TEST(MilsteinTests, RejectsEmptyDerivativeCallback) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    DiffusionDerivativeFunction derivative;

    EXPECT_THROW(
        simulate_sde_milstein(
            10, 42, 0.0, 1.0, drift, diffusion, derivative
        ),
        std::invalid_argument
    );
}

TEST(MilsteinTests, RejectsNonFiniteDerivativeResult) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    const auto derivative = [](double, double) {
        return std::numeric_limits<double>::quiet_NaN();
    };

    EXPECT_THROW(
        simulate_sde_milstein(
            10, 42, 0.0, 1.0, drift, diffusion, derivative
        ),
        std::invalid_argument
    );
}

TEST(SdeBatchTests, EulerMaruyamaBatchHasCorrectShape) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    const auto diffusion = [](double, double) {
        return 1.0;
    };

    const auto paths = simulate_sde_euler_maruyama_batch(
        10, 50, 42, 0.0, 1.0, drift, diffusion
    );

    ASSERT_EQ(paths.size(), 10);

    for (const auto& path : paths) {
        EXPECT_EQ(path.values.size(), 51);
        EXPECT_EQ(path.times.size(), 51);
    }
}

TEST(SdeBatchTests, EulerMaruyamaBatchIsReproducible) {
    const auto drift = [](double, double) {
        return 0.1;
    };

    const auto diffusion = [](double, double) {
        return 0.5;
    };

    const auto first = simulate_sde_euler_maruyama_batch(
        5, 50, 1234, 1.0, 1.0, drift, diffusion
    );

    const auto second = simulate_sde_euler_maruyama_batch(
        5, 50, 1234, 1.0, 1.0, drift, diffusion
    );

    ASSERT_EQ(first.size(), second.size());

    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].values, second[i].values);
    }
}

TEST(SdeBatchTests, RejectsZeroPathCount) {
    const auto drift = [](double, double) {
        return 0.0;
    };

    const auto diffusion = [](double, double) {
        return 0.0;
    };

    EXPECT_THROW(
        simulate_sde_euler_maruyama_batch(
            0, 10, 42, 0.0, 1.0, drift, diffusion
        ),
        std::invalid_argument
    );
}

TEST(ParticleTransportTests, PathHasCorrectNumberOfPositions) {
    ParticleTransportOptions options;
    options.initial_position = {0.0, 0.0, 0.0};
    options.drift = {0.0, 0.0, 0.0};

    const auto path = simulate_particle_transport(100, 42, options);

    EXPECT_EQ(path.positions.size(), 101);
    EXPECT_EQ(path.times.size(), 101);
}

TEST(ParticleTransportTests, PathPreservesNumberOfDimensions) {
    ParticleTransportOptions options;
    options.initial_position = {1.0, 2.0, 3.0, 4.0};
    options.drift = {0.0, 0.0, 0.0, 0.0};

    const auto path = simulate_particle_transport(20, 42, options);

    for (const auto& position : path.positions) {
        EXPECT_EQ(position.size(), 4);
    }
}

TEST(ParticleTransportTests, UsesConfiguredInitialPosition) {
    ParticleTransportOptions options;
    options.initial_position = {2.0, 4.0, 6.0};
    options.drift = {0.0, 0.0, 0.0};

    const auto path = simulate_particle_transport(10, 42, options);

    ASSERT_EQ(path.positions.front().size(), 3);

    EXPECT_DOUBLE_EQ(path.positions.front()[0], 2.0);
    EXPECT_DOUBLE_EQ(path.positions.front()[1], 4.0);
    EXPECT_DOUBLE_EQ(path.positions.front()[2], 6.0);
}

TEST(ParticleTransportTests, ZeroDiffusionProducesDeterministicMotion) {
    ParticleTransportOptions options;
    options.initial_position = {1.0, 2.0};
    options.drift = {2.0, -1.0};
    options.diffusion = 0.0;
    options.time_step = 0.1;

    const auto path = simulate_particle_transport(10, 42, options);

    EXPECT_NEAR(path.positions.back()[0], 3.0, tolerance);
    EXPECT_NEAR(path.positions.back()[1], 1.0, tolerance);
}

TEST(ParticleTransportTests, UsesConfiguredTimeStep) {
    ParticleTransportOptions options;
    options.initial_position = {0.0};
    options.drift = {0.0};
    options.diffusion = 0.0;
    options.time_step = 0.25;

    const auto path = simulate_particle_transport(8, 42, options);

    EXPECT_DOUBLE_EQ(path.times.front(), 0.0);
    EXPECT_DOUBLE_EQ(path.times.back(), 2.0);
}

TEST(ParticleTransportTests, IsReproducible) {
    ParticleTransportOptions options;
    options.initial_position = {0.0, 0.0};
    options.drift = {0.1, -0.2};
    options.diffusion = 0.5;

    const auto first = simulate_particle_transport(100, 1234, options);
    const auto second = simulate_particle_transport(100, 1234, options);

    EXPECT_EQ(first.positions, second.positions);
    EXPECT_EQ(first.times, second.times);
}

TEST(ParticleTransportTests, RejectsEmptyInitialPosition) {
    ParticleTransportOptions options;
    options.drift = {};

    EXPECT_THROW(
        simulate_particle_transport(10, 42, options),
        std::invalid_argument
    );
}

TEST(ParticleTransportTests, RejectsMismatchedDriftDimensions) {
    ParticleTransportOptions options;
    options.initial_position = {0.0, 0.0};
    options.drift = {0.0};

    EXPECT_THROW(
        simulate_particle_transport(10, 42, options),
        std::invalid_argument
    );
}

TEST(ParticleTransportTests, RejectsNegativeDiffusion) {
    ParticleTransportOptions options;
    options.initial_position = {0.0};
    options.drift = {0.0};
    options.diffusion = -1.0;

    EXPECT_THROW(
        simulate_particle_transport(10, 42, options),
        std::invalid_argument
    );
}

TEST(ParticleTransportTests, RejectsNonPositiveTimeStep) {
    ParticleTransportOptions options;
    options.initial_position = {0.0};
    options.drift = {0.0};
    options.time_step = 0.0;

    EXPECT_THROW(
        simulate_particle_transport(10, 42, options),
        std::invalid_argument
    );
}

TEST(ParticleTransportTests, RejectsZeroSteps) {
    ParticleTransportOptions options;
    options.initial_position = {0.0};
    options.drift = {0.0};

    EXPECT_THROW(
        simulate_particle_transport(0, 42, options),
        std::invalid_argument
    );
}

TEST(ParticleTransportBatchTests, BatchHasCorrectShape) {
    ParticleTransportOptions options;
    options.initial_position = {0.0, 0.0};
    options.drift = {0.1, 0.2};

    const auto paths = simulate_particle_transport_batch(
        6, 20, 42, options
    );

    ASSERT_EQ(paths.size(), 6);

    for (const auto& path : paths) {
        EXPECT_EQ(path.positions.size(), 21);
        EXPECT_EQ(path.times.size(), 21);

        for (const auto& position : path.positions) {
            EXPECT_EQ(position.size(), 2);
        }
    }
}

TEST(ParticleTransportBatchTests, BatchIsReproducible) {
    ParticleTransportOptions options;
    options.initial_position = {0.0, 0.0};
    options.drift = {0.1, 0.2};

    const auto first = simulate_particle_transport_batch(
        5, 20, 1234, options
    );

    const auto second = simulate_particle_transport_batch(
        5, 20, 1234, options
    );

    ASSERT_EQ(first.size(), second.size());

    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(first[i].positions, second[i].positions);
    }
}

TEST(ParticleTransportBatchTests, RejectsZeroPathCount) {
    ParticleTransportOptions options;
    options.initial_position = {0.0};
    options.drift = {0.0};

    EXPECT_THROW(
        simulate_particle_transport_batch(0, 10, 42, options),
        std::invalid_argument
    );
}

TEST(RandomWalkSeedTests, SeedDerivationIsReproducible) {
    const auto first = derive_random_walk_seed(42, 5);
    const auto second = derive_random_walk_seed(42, 5);

    EXPECT_EQ(first, second);
}

TEST(RandomWalkSeedTests, DifferentStreamIdsProduceDifferentSeeds) {
    const auto first = derive_random_walk_seed(42, 1);
    const auto second = derive_random_walk_seed(42, 2);

    EXPECT_NE(first, second);
}

}
}
