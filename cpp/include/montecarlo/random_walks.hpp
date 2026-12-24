```cpp
#pragma once

/**
 * @file random_walks.hpp
 * @brief Stochastic paths, random walks, and diffusion-process simulations.
 *
 * Declares result and options types for one- and multi-dimensional random
 * walks, Brownian and geometric Brownian motion, scalar stochastic
 * differential equation solvers, and particle transport simulations.
 *
 * Simulations use explicitly supplied random seeds. Batch functions derive
 * separate deterministic seeds for individual paths from the supplied
 * master seed.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace montecarlo {

/**
 * @brief One-dimensional path represented by a sequence of values.
 */
using ScalarPath = std::vector<double>;

/**
 * @brief State vector containing one value per spatial dimension.
 */
using VectorState = std::vector<double>;

/**
 * @brief Multidimensional path represented by a sequence of states.
 */
using VectorPath = std::vector<VectorState>;

/**
 * @brief Collection of one-dimensional simulation paths.
 */
using ScalarPaths = std::vector<ScalarPath>;

/**
 * @brief Collection of multidimensional simulation paths.
 */
using VectorPaths = std::vector<VectorPath>;

/**
 * @brief Time points and values for a simulated Brownian motion path.
 *
 * The times and values vectors have the same length. The first value is
 * the initial value, and each subsequent value corresponds to the
 * corresponding time point.
 */
struct BrownianPath {
    /// Simulation time points, including the initial and final times.
    ScalarPath times;

    /// Simulated Brownian motion values at the corresponding time points.
    ScalarPath values;
};

/**
 * @brief Time points and values for a geometric Brownian motion path.
 *
 * The times and values vectors have the same length. The first value is
 * the initial value, and each subsequent value corresponds to the
 * corresponding time point.
 */
struct GeometricBrownianPath {
    /// Simulation time points, including the initial and final times.
    ScalarPath times;

    /// Simulated geometric Brownian motion values.
    ScalarPath values;
};

/**
 * @brief Time points and values produced by a scalar SDE solver.
 *
 * The times and values vectors have the same length. The first value is
 * the supplied initial state.
 */
struct SdePath {
    /// Simulation time points, including the initial and final times.
    ScalarPath times;

    /// Simulated scalar state at each time point.
    ScalarPath values;
};

/**
 * @brief Time points and multidimensional positions for particle transport.
 *
 * Each entry in positions is a state vector whose length equals the number
 * of spatial dimensions. The first position is the supplied initial state.
 */
struct ParticleTransportPath {
    /// Simulation time points, including the initial and final times.
    ScalarPath times;

    /// Particle positions corresponding to each time point.
    VectorPath positions;
};

/**
 * @brief Parameters controlling a one-dimensional discrete random walk.
 */
struct RandomWalkOptions {
    /// Starting position of the walk.
    double initial_position = 0.0;

    /// Non-negative magnitude of each step.
    double step_size = 1.0;

    /// Probability of taking an upward step, in the interval [0, 1].
    double probability_up = 0.5;
};

/**
 * @brief Initial value, duration, and volatility for Brownian motion.
 */
struct BrownianOptions {
    /// Value of the process at the initial time.
    double initial_value = 0.0;

    /// Total simulation duration; must be non-negative.
    double duration = 1.0;

    /// Non-negative volatility scaling the Brownian increments.
    double volatility = 1.0;
};

/**
 * @brief Parameters for geometric Brownian motion.
 *
 * The simulated process uses an exponential discretisation with the
 * specified drift and volatility.
 */
struct GeometricBrownianOptions {
    /// Strictly positive initial process value.
    double initial_value = 1.0;

    /// Drift coefficient of the process.
    double drift = 0.05;

    /// Non-negative volatility coefficient.
    double volatility = 0.2;

    /// Total simulation duration; must be non-negative.
    double duration = 1.0;
};

/**
 * @brief Initial state and coefficients for multidimensional particle transport.
 *
 * The initial_position and drift vectors must have the same non-zero
 * dimension. Each coordinate evolves using its corresponding drift value
 * and a normally distributed diffusion increment.
 */
struct ParticleTransportOptions {
    /// Initial particle position, with one value per spatial dimension.
    VectorState initial_position;

    /// Constant drift coefficient for each spatial dimension.
    VectorState drift;

    /// Non-negative diffusion strength shared by all dimensions.
    double diffusion = 1.0;

    /// Strictly positive time interval between simulation steps.
    double time_step = 0.01;
};

/**
 * @brief Callback representing the drift coefficient of a scalar SDE.
 *
 * The callback receives the current simulation time and process state.
 *
 * @param time Current simulation time.
 * @param state Current process state.
 * @return Drift coefficient at the supplied time and state.
 */
using DriftFunction = std::function<double(double time, double state)>;

/**
 * @brief Callback representing the diffusion coefficient of a scalar SDE.
 *
 * The callback receives the current simulation time and process state.
 *
 * @param time Current simulation time.
 * @param state Current process state.
 * @return Diffusion coefficient at the supplied time and state.
 */
using DiffusionFunction = std::function<double(double time, double state)>;

/**
 * @brief Callback representing the state derivative of an SDE diffusion coefficient.
 *
 * Used by the Milstein solver to evaluate the derivative of the diffusion
 * coefficient with respect to the process state.
 *
 * @param time Current simulation time.
 * @param state Current process state.
 * @return Derivative of the diffusion coefficient with respect to state.
 */
using DiffusionDerivativeFunction =
    std::function<double(double time, double state)>;

/**
 * @brief Derives a deterministic seed for an individual random stream.
 *
 * Mixes a master seed and stream identifier to produce a seed suitable
 * for a separate simulation path. Batch simulation functions use this
 * helper to derive per-path seeds.
 *
 * @param master_seed Seed shared by the simulation or batch.
 * @param stream_id Identifier of the individual random stream.
 * @return Deterministically derived 64-bit seed.
 */
std::uint64_t derive_random_walk_seed(
    std::uint64_t master_seed,
    std::uint64_t stream_id
);

/**
 * @brief Simulates a one-dimensional discrete random walk.
 *
 * At each step, the position increases or decreases by step_size.
 * The probability of an upward step is specified by options.
 *
 * @param steps Number of simulation steps; must be greater than zero.
 * @param seed Random number generator seed.
 * @param options Random walk configuration.
 * @return Path containing the initial position and all subsequent positions.
 *
 * @throws std::invalid_argument If steps is zero or an option is invalid.
 * @throws std::length_error If the requested path is too large.
 * @throws std::overflow_error If a simulated position becomes non-finite.
 */
ScalarPath simulate_random_walk_1d(
    std::size_t steps,
    std::uint64_t seed,
    const RandomWalkOptions& options = {});

/**
 * @brief Simulates a discrete random walk with multiple independent coordinates.
 *
 * Each coordinate independently moves upward or downward by step_size
 * at each step, with equal probability.
 *
 * @param steps Number of simulation steps; must be greater than zero.
 * @param dimensions Number of coordinates in each state; must be positive.
 * @param seed Random number generator seed.
 * @param initial_position Initial value assigned to every coordinate.
 * @param step_size Non-negative magnitude of each coordinate's movement.
 * @return Path containing the initial state and all subsequent states.
 *
 * @throws std::invalid_argument If steps or dimensions are zero, or if
 *         initial_position or step_size is invalid.
 * @throws std::length_error If the requested path is too large.
 * @throws std::overflow_error If a simulated coordinate becomes non-finite.
 */
VectorPath simulate_random_walk_multidimensional(
    std::size_t steps,
    std::size_t dimensions,
    std::uint64_t seed,
    double initial_position = 0.0,
    double step_size = 1.0);

/**
 * @brief Simulates a batch of one-dimensional random walks.
 *
 * Each path receives a deterministic seed derived from the master seed
 * and its path index.
 *
 * @param path_count Number of paths; must be greater than zero.
 * @param steps Number of simulation steps per path; must be greater than zero.
 * @param seed Master random number generator seed.
 * @param options Random walk configuration shared by all paths.
 * @return Collection of independently seeded random walk paths.
 *
 * @throws std::invalid_argument If the batch size, step count, or options
 *         are invalid.
 * @throws std::length_error If the requested batch or path size is too large.
 * @throws std::overflow_error If a simulated position becomes non-finite.
 */
ScalarPaths simulate_random_walk_1d_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const RandomWalkOptions& options = {});

/**
 * @brief Simulates a batch of multidimensional random walks.
 *
 * Each path receives a deterministic seed derived from the master seed
 * and its path index. Coordinates within each path move independently.
 *
 * @param path_count Number of paths; must be greater than zero.
 * @param steps Number of simulation steps per path; must be greater than zero.
 * @param dimensions Number of coordinates in each state; must be positive.
 * @param seed Master random number generator seed.
 * @param initial_position Initial value assigned to every coordinate.
 * @param step_size Non-negative magnitude of each coordinate's movement.
 * @return Collection of independently seeded multidimensional paths.
 *
 * @throws std::invalid_argument If the batch size, step count, dimensions,
 *         or parameter values are invalid.
 * @throws std::length_error If the requested batch or path size is too large.
 * @throws std::overflow_error If a simulated coordinate becomes non-finite.
 */
VectorPaths simulate_random_walk_multidimensional_batch(
    std::size_t path_count,
    std::size_t steps,
    std::size_t dimensions,
    std::uint64_t seed,
    double initial_position = 0.0,
    double step_size = 1.0);

/**
 * @brief Simulates a Brownian motion path.
 *
 * The process is discretised using normally distributed increments with
 * standard deviation volatility * sqrt(dt), where dt is the duration
 * divided by the number of steps.
 *
 * @param steps Number of time intervals; must be greater than zero.
 * @param seed Random number generator seed.
 * @param options Brownian motion configuration.
 * @return Brownian path containing its time grid and simulated values.
 *
 * @throws std::invalid_argument If steps or any option is invalid.
 * @throws std::length_error If the requested path is too large.
 * @throws std::overflow_error If a simulated value becomes non-finite.
 */
BrownianPath simulate_brownian_motion(
    std::size_t steps,
    std::uint64_t seed,
    const BrownianOptions& options = {});

/**
 * @brief Simulates a batch of independent Brownian motion paths.
 *
 * Each path receives a deterministic seed derived from the master seed
 * and its path index. All paths share the same Brownian motion options.
 *
 * @param path_count Number of paths; must be greater than zero.
 * @param steps Number of time intervals per path; must be greater than zero.
 * @param seed Master random number generator seed.
 * @param options Brownian motion configuration shared by all paths.
 * @return Collection of Brownian motion paths.
 *
 * @throws std::invalid_argument If the batch size, step count, or options
 *         are invalid.
 * @throws std::length_error If the requested batch or path size is too large.
 * @throws std::overflow_error If a simulated value becomes non-finite.
 */
std::vector<BrownianPath> simulate_brownian_motion_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const BrownianOptions& options = {});

/**
 * @brief Simulates a geometric Brownian motion path.
 *
 * Uses the exponential discretisation
 *
 * \f[
 * X_{t+\Delta t} =
 * X_t \exp\left[
 * \left(\mu-\frac{\sigma^2}{2}\right)\Delta t
 * + \sigma\sqrt{\Delta t}Z
 * \right],
 * \f]
 *
 * where \f$\mu\f$ is drift, \f$\sigma\f$ is volatility, and \f$Z\f$ is
 * a standard normal random variable.
 *
 * @param steps Number of time intervals; must be greater than zero.
 * @param seed Random number generator seed.
 * @param options Geometric Brownian motion configuration.
 * @return Path containing its time grid and simulated values.
 *
 * @throws std::invalid_argument If steps or any option is invalid.
 * @throws std::length_error If the requested path is too large.
 * @throws std::overflow_error If a simulated value becomes non-finite.
 */
GeometricBrownianPath simulate_geometric_brownian_motion(
    std::size_t steps,
    std::uint64_t seed,
    const GeometricBrownianOptions& options = {});

/**
 * @brief Simulates a batch of independent geometric Brownian motion paths.
 *
 * Each path receives a deterministic seed derived from the master seed
 * and its path index. All paths share the same process parameters.
 *
 * @param path_count Number of paths; must be greater than zero.
 * @param steps Number of time intervals per path; must be greater than zero.
 * @param seed Master random number generator seed.
 * @param options Geometric Brownian motion configuration shared by all paths.
 * @return Collection of geometric Brownian motion paths.
 *
 * @throws std::invalid_argument If the batch size, step count, or options
 *         are invalid.
 * @throws std::length_error If the requested batch or path size is too large.
 * @throws std::overflow_error If a simulated value becomes non-finite.
 */
std::vector<GeometricBrownianPath> simulate_geometric_brownian_motion_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const GeometricBrownianOptions& options = {});

/**
 * @brief Solves a scalar stochastic differential equation using Euler-Maruyama.
 *
 * Approximates
 *
 * \f[
 * dX_t = a(t,X_t)\,dt + b(t,X_t)\,dW_t
 * \f]
 *
 * using the update
 *
 * \f[
 * X_{n+1} = X_n + a(t_n,X_n)\Delta t
 * + b(t_n,X_n)\sqrt{\Delta t}Z_n.
 * \f]
 *
 * @param steps Number of time intervals; must be greater than zero.
 * @param seed Random number generator seed.
 * @param initial_value Initial process state.
 * @param duration Non-negative total simulation duration.
 * @param drift Drift coefficient callback.
 * @param diffusion Diffusion coefficient callback.
 * @return SDE path containing its time grid and simulated values.
 *
 * @throws std::invalid_argument If steps, initial_value, duration, or either
 *         callback is invalid, or a callback returns a non-finite value.
 * @throws std::length_error If the requested path is too large.
 * @throws std::overflow_error If a simulated state becomes non-finite.
 *
 * @note Exceptions thrown by user callbacks propagate to the caller.
 */
SdePath simulate_sde_euler_maruyama(
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion);

/**
 * @brief Solves a scalar stochastic differential equation using the Milstein scheme.
 *
 * Uses the scalar Milstein update
 *
 * \f[
 * X_{n+1} = X_n + a_n\Delta t + b_n\Delta W_n
 * + \frac{1}{2}b_n b'_n
 * \left((\Delta W_n)^2-\Delta t\right),
 * \f]
 *
 * where \f$b'_n\f$ is supplied by the diffusion derivative callback.
 *
 * @param steps Number of time intervals; must be greater than zero.
 * @param seed Random number generator seed.
 * @param initial_value Initial process state.
 * @param duration Non-negative total simulation duration.
 * @param drift Drift coefficient callback.
 * @param diffusion Diffusion coefficient callback.
 * @param diffusion_derivative Derivative of the diffusion coefficient with
 *        respect to the process state.
 * @return SDE path containing its time grid and simulated values.
 *
 * @throws std::invalid_argument If steps, initial_value, duration, or any
 *         callback is invalid, or a callback returns a non-finite value.
 * @throws std::length_error If the requested path is too large.
 * @throws std::overflow_error If a simulated state becomes non-finite.
 *
 * @note Exceptions thrown by user callbacks propagate to the caller.
 */
SdePath simulate_sde_milstein(
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion,
    const DiffusionDerivativeFunction& diffusion_derivative);

/**
 * @brief Simulates a batch of independent Euler-Maruyama SDE paths.
 *
 * Each path receives a deterministic seed derived from the master seed.
 * All paths share the same initial value, duration, drift callback, and
 * diffusion callback.
 *
 * @param path_count Number of paths; must be greater than zero.
 * @param steps Number of time intervals per path; must be greater than zero.
 * @param seed Master random number generator seed.
 * @param initial_value Initial state for every path.
 * @param duration Non-negative total simulation duration.
 * @param drift Drift coefficient callback.
 * @param diffusion Diffusion coefficient callback.
 * @return Collection of independently seeded SDE paths.
 *
 * @throws std::invalid_argument If the batch size, step count, initial value,
 *         duration, callbacks, or callback results are invalid.
 * @throws std::length_error If the requested batch or path size is too large.
 * @throws std::overflow_error If a simulated state becomes non-finite.
 *
 * @note Exceptions thrown by user callbacks propagate to the caller.
 */
std::vector<SdePath> simulate_sde_euler_maruyama_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion);

/**
 * @brief Simulates multidimensional particle transport with drift and diffusion.
 *
 * Each coordinate evolves according to its configured drift and an
 * independent normally distributed diffusion increment:
 *
 * \f[
 * X_{n+1}^{(j)} = X_n^{(j)}
 * + v^{(j)}\Delta t
 * + D\sqrt{\Delta t}Z_n^{(j)}.
 * \f]
 *
 * @param steps Number of simulation steps; must be greater than zero.
 * @param seed Random number generator seed.
 * @param options Initial position, drift vector, diffusion strength, and
 *        time step.
 * @return Particle transport path containing time points and positions.
 *
 * @throws std::invalid_argument If steps or the particle options are invalid.
 * @throws std::length_error If the requested path or random sample allocation
 *         is too large.
 * @throws std::overflow_error If a simulated position becomes non-finite.
 */
ParticleTransportPath simulate_particle_transport(
    std::size_t steps,
    std::uint64_t seed,
    const ParticleTransportOptions& options);

/**
 * @brief Simulates a batch of independent particle transport paths.
 *
 * Each path receives a deterministic seed derived from the master seed.
 * All paths share the same initial positions, drift vector, diffusion
 * strength, and time step.
 *
 * @param path_count Number of paths; must be greater than zero.
 * @param steps Number of simulation steps per path; must be greater than zero.
 * @param seed Master random number generator seed.
 * @param options Particle transport configuration shared by all paths.
 * @return Collection of independently seeded particle transport paths.
 *
 * @throws std::invalid_argument If the batch size, step count, or particle
 *         options are invalid.
 * @throws std::length_error If the requested batch, path, or random sample
 *         allocation is too large.
 * @throws std::overflow_error If a simulated position becomes non-finite.
 */
std::vector<ParticleTransportPath> simulate_particle_transport_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const ParticleTransportOptions& options);

} // namespace montecarlo
```