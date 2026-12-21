#pragma once

/**
 * @file random_walks.hpp
 * @brief Stochastic paths, random walks, and diffusion-process simulations.
 *
 * Declares result and options types for one- and multi-dimensional walks,
 * Brownian and geometric Brownian motion, scalar SDE solvers, and particle
 * transport simulations, including supported batch variants.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace montecarlo {

// Path and state aliases used by the stochastic-process result types.
using ScalarPath = std::vector<double>;
using VectorState = std::vector<double>;
using VectorPath = std::vector<VectorState>;
using ScalarPaths = std::vector<ScalarPath>;
using VectorPaths = std::vector<VectorPath>;

/// Time points and values for a simulated Brownian path.
struct BrownianPath {
    ScalarPath times;
    ScalarPath values;
};

/// Time points and values for a geometric Brownian motion path.
struct GeometricBrownianPath {
    ScalarPath times;
    ScalarPath values;
};

/// Time points and values produced by a scalar SDE solver.
struct SdePath {
    ScalarPath times;
    ScalarPath values;
};

/// Time points and multi-dimensional particle positions.
struct ParticleTransportPath {
    ScalarPath times;
    VectorPath positions;
};

/// Parameters controlling a one-dimensional discrete random walk.
struct RandomWalkOptions {
    double initial_position = 0.0;
    double step_size = 1.0;
    double probability_up = 0.5;
};

/// Initial value, duration, and volatility for Brownian motion.
struct BrownianOptions {
    double initial_value = 0.0;
    double duration = 1.0;
    double volatility = 1.0;
};

/// Parameters for geometric Brownian motion.
struct GeometricBrownianOptions {
    double initial_value = 1.0;
    double drift = 0.05;
    double volatility = 0.2;
    double duration = 1.0;
};

/// Initial state, drift, diffusion strength, and time step for transport.
struct ParticleTransportOptions {
    VectorState initial_position;
    VectorState drift;
    double diffusion = 1.0;
    double time_step = 0.01;
};

/// User-supplied drift, diffusion, and diffusion-derivative callbacks.
using DriftFunction = std::function<double(double time, double state)>;
using DiffusionFunction = std::function<double(double time, double state)>;
using DiffusionDerivativeFunction = std::function<double(double time, double state)>;

std::uint64_t derive_random_walk_seed(std::uint64_t master_seed,
                                     std::uint64_t stream_id);

// Discrete random walks, including batch simulation variants.
ScalarPath simulate_random_walk_1d(
    std::size_t steps,
    std::uint64_t seed,
    const RandomWalkOptions& options = {});

VectorPath simulate_random_walk_multidimensional(
    std::size_t steps,
    std::size_t dimensions,
    std::uint64_t seed,
    double initial_position = 0.0,
    double step_size = 1.0);

ScalarPaths simulate_random_walk_1d_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const RandomWalkOptions& options = {});

VectorPaths simulate_random_walk_multidimensional_batch(
    std::size_t path_count,
    std::size_t steps,
    std::size_t dimensions,
    std::uint64_t seed,
    double initial_position = 0.0,
    double step_size = 1.0);

// Brownian and geometric Brownian motion paths.
BrownianPath simulate_brownian_motion(
    std::size_t steps,
    std::uint64_t seed,
    const BrownianOptions& options = {});

std::vector<BrownianPath> simulate_brownian_motion_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const BrownianOptions& options = {});

GeometricBrownianPath simulate_geometric_brownian_motion(
    std::size_t steps,
    std::uint64_t seed,
    const GeometricBrownianOptions& options = {});

std::vector<GeometricBrownianPath> simulate_geometric_brownian_motion_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const GeometricBrownianOptions& options = {});

// Scalar stochastic differential equation solvers.
SdePath simulate_sde_euler_maruyama(
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion);

SdePath simulate_sde_milstein(
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion,
    const DiffusionDerivativeFunction& diffusion_derivative);

std::vector<SdePath> simulate_sde_euler_maruyama_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion);

// Multi-dimensional particle transport simulations.
ParticleTransportPath simulate_particle_transport(
    std::size_t steps,
    std::uint64_t seed,
    const ParticleTransportOptions& options);

std::vector<ParticleTransportPath> simulate_particle_transport_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const ParticleTransportOptions& options);

}