#include "montecarlo/random_walks.hpp"
#include "montecarlo/random.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace montecarlo {
namespace {

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double minimum_uniform = std::numeric_limits<double>::min();

void validate_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

void validate_nonnegative(double value, const char* name) {
    validate_finite(value, name);
    if (value < 0.0) {
        throw std::invalid_argument(std::string(name) + " must be non-negative");
    }
}

void validate_positive(double value, const char* name) {
    validate_finite(value, name);
    if (value <= 0.0) {
        throw std::invalid_argument(std::string(name) + " must be positive");
    }
}

void validate_probability(double value, const char* name) {
    validate_finite(value, name);
    if (value < 0.0 || value > 1.0) {
        throw std::invalid_argument(std::string(name) + " must be in [0, 1]");
    }
}

template <typename Function>
void validate_nonempty_function(const Function& function, const char* name) {
    if (!function) {
        throw std::invalid_argument(std::string(name) + " callback must not be empty");
    }
}

ScalarPath standard_normal_samples(std::size_t count, std::uint64_t seed) {
    if (count == 0) {
        return {};
    }

    const std::size_t uniform_count = count + (count % 2);
    const auto uniforms = uniform_samples(uniform_count, seed);
    ScalarPath normals;
    normals.reserve(count);

    for (std::size_t i = 0; i < uniform_count; i += 2) {
        const double u1 = std::max(uniforms[i], minimum_uniform);
        const double u2 = uniforms[i + 1];
        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = 2.0 * pi * u2;

        normals.push_back(radius * std::cos(angle));
        if (normals.size() < count) {
            normals.push_back(radius * std::sin(angle));
        }
    }

    return normals;
}

ScalarPath make_time_grid(std::size_t steps, double duration) {
    ScalarPath times(steps + 1);
    const double time_step = duration / static_cast<double>(steps);
    for (std::size_t i = 0; i <= steps; ++i) {
        times[i] = static_cast<double>(i) * time_step;
    }
    times.back() = duration;
    return times;
}

void validate_step_count(std::size_t steps) {
    if (steps == 0) {
        throw std::invalid_argument("steps must be greater than zero");
    }
}

void validate_particle_options(const ParticleTransportOptions& options) {
    if (options.initial_position.empty()) {
        throw std::invalid_argument("initial_position must contain at least one dimension");
    }
    if (options.drift.size() != options.initial_position.size()) {
        throw std::invalid_argument("drift and initial_position must have equal dimensions");
    }
    for (double value : options.initial_position) {
        validate_finite(value, "initial_position values");
    }
    for (double value : options.drift) {
        validate_finite(value, "drift values");
    }
    validate_nonnegative(options.diffusion, "diffusion");
    validate_positive(options.time_step, "time_step");
}

}

std::uint64_t derive_random_walk_seed(std::uint64_t master_seed,
                                     std::uint64_t stream_id) {
    std::uint64_t value = master_seed +
        0x9E3779B97F4A7C15ULL * (stream_id + 1ULL);
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

ScalarPath simulate_random_walk_1d(
    std::size_t steps,
    std::uint64_t seed,
    const RandomWalkOptions& options) {
    validate_step_count(steps);
    validate_finite(options.initial_position, "initial_position");
    validate_nonnegative(options.step_size, "step_size");
    validate_probability(options.probability_up, "probability_up");

    const auto uniforms = uniform_samples(steps, seed);
    ScalarPath path(steps + 1);
    path[0] = options.initial_position;

    for (std::size_t i = 0; i < steps; ++i) {
        const double direction = uniforms[i] < options.probability_up ? 1.0 : -1.0;
        path[i + 1] = path[i] + direction * options.step_size;
    }
    return path;
}

VectorPath simulate_random_walk_multidimensional(
    std::size_t steps,
    std::size_t dimensions,
    std::uint64_t seed,
    double initial_position,
    double step_size) {
    validate_step_count(steps);
    if (dimensions == 0) {
        throw std::invalid_argument("dimensions must be greater than zero");
    }
    validate_finite(initial_position, "initial_position");
    validate_nonnegative(step_size, "step_size");

    if (steps > std::numeric_limits<std::size_t>::max() / dimensions) {
        throw std::length_error("requested random walk is too large");
    }

    const auto uniforms = uniform_samples(steps * dimensions, seed);
    VectorPath path(steps + 1, VectorState(dimensions, initial_position));

    for (std::size_t step = 0; step < steps; ++step) {
        for (std::size_t dimension = 0; dimension < dimensions; ++dimension) {
            const std::size_t index = step * dimensions + dimension;
            const double direction = uniforms[index] < 0.5 ? 1.0 : -1.0;
            path[step + 1][dimension] =
                path[step][dimension] + direction * step_size;
        }
    }
    return path;
}

ScalarPaths simulate_random_walk_1d_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const RandomWalkOptions& options) {
    if (path_count == 0) {
        throw std::invalid_argument("path_count must be greater than zero");
    }
    ScalarPaths paths;
    paths.reserve(path_count);
    for (std::size_t path = 0; path < path_count; ++path) {
        paths.push_back(simulate_random_walk_1d(
            steps, derive_random_walk_seed(seed, path), options));
    }
    return paths;
}

VectorPaths simulate_random_walk_multidimensional_batch(
    std::size_t path_count,
    std::size_t steps,
    std::size_t dimensions,
    std::uint64_t seed,
    double initial_position,
    double step_size) {
    if (path_count == 0) {
        throw std::invalid_argument("path_count must be greater than zero");
    }
    VectorPaths paths;
    paths.reserve(path_count);
    for (std::size_t path = 0; path < path_count; ++path) {
        paths.push_back(simulate_random_walk_multidimensional(
            steps, dimensions, derive_random_walk_seed(seed, path),
            initial_position, step_size));
    }
    return paths;
}

BrownianPath simulate_brownian_motion(
    std::size_t steps,
    std::uint64_t seed,
    const BrownianOptions& options) {
    validate_step_count(steps);
    validate_finite(options.initial_value, "initial_value");
    validate_nonnegative(options.duration, "duration");

    BrownianPath result;
    result.times = make_time_grid(steps, options.duration);
    result.values.resize(steps + 1);
    result.values[0] = options.initial_value;

    const auto normals = standard_normal_samples(steps, seed);
    const double scale = std::sqrt(options.duration / static_cast<double>(steps));
    for (std::size_t i = 0; i < steps; ++i) {
        result.values[i + 1] = result.values[i] + scale * normals[i];
    }
    return result;
}

std::vector<BrownianPath> simulate_brownian_motion_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const BrownianOptions& options) {
    if (path_count == 0) {
        throw std::invalid_argument("path_count must be greater than zero");
    }
    std::vector<BrownianPath> paths;
    paths.reserve(path_count);
    for (std::size_t path = 0; path < path_count; ++path) {
        paths.push_back(simulate_brownian_motion(
            steps, derive_random_walk_seed(seed, path), options));
    }
    return paths;
}

GeometricBrownianPath simulate_geometric_brownian_motion(
    std::size_t steps,
    std::uint64_t seed,
    const GeometricBrownianOptions& options) {
    validate_step_count(steps);
    validate_positive(options.initial_value, "initial_value");
    validate_finite(options.drift, "drift");
    validate_nonnegative(options.volatility, "volatility");
    validate_nonnegative(options.duration, "duration");

    GeometricBrownianPath result;
    result.times = make_time_grid(steps, options.duration);
    result.values.resize(steps + 1);
    result.values[0] = options.initial_value;

    const auto normals = standard_normal_samples(steps, seed);
    const double dt = options.duration / static_cast<double>(steps);
    const double drift_term =
        (options.drift - 0.5 * options.volatility * options.volatility) * dt;
    const double diffusion_scale = options.volatility * std::sqrt(dt);

    for (std::size_t i = 0; i < steps; ++i) {
        const double exponent = drift_term + diffusion_scale * normals[i];
        result.values[i + 1] = result.values[i] * std::exp(exponent);
        if (!std::isfinite(result.values[i + 1])) {
            throw std::overflow_error("geometric Brownian motion produced a non-finite value");
        }
    }
    return result;
}

std::vector<GeometricBrownianPath> simulate_geometric_brownian_motion_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const GeometricBrownianOptions& options) {
    if (path_count == 0) {
        throw std::invalid_argument("path_count must be greater than zero");
    }
    std::vector<GeometricBrownianPath> paths;
    paths.reserve(path_count);
    for (std::size_t path = 0; path < path_count; ++path) {
        paths.push_back(simulate_geometric_brownian_motion(
            steps, derive_random_walk_seed(seed, path), options));
    }
    return paths;
}

SdePath simulate_sde_euler_maruyama(
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion) {
    validate_step_count(steps);
    validate_finite(initial_value, "initial_value");
    validate_nonnegative(duration, "duration");
    validate_nonempty_function(drift, "drift");
    validate_nonempty_function(diffusion, "diffusion");

    SdePath result;
    result.times = make_time_grid(steps, duration);
    result.values.resize(steps + 1);
    result.values[0] = initial_value;

    const auto normals = standard_normal_samples(steps, seed);
    const double dt = duration / static_cast<double>(steps);
    const double sqrt_dt = std::sqrt(dt);

    for (std::size_t i = 0; i < steps; ++i) {
        const double time = result.times[i];
        const double state = result.values[i];
        const double drift_value = drift(time, state);
        const double diffusion_value = diffusion(time, state);
        validate_finite(drift_value, "drift callback result");
        validate_finite(diffusion_value, "diffusion callback result");

        result.values[i + 1] = state + drift_value * dt +
            diffusion_value * sqrt_dt * normals[i];
        if (!std::isfinite(result.values[i + 1])) {
            throw std::overflow_error("Euler-Maruyama produced a non-finite value");
        }
    }
    return result;
}

SdePath simulate_sde_milstein(
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion,
    const DiffusionDerivativeFunction& diffusion_derivative) {
    validate_step_count(steps);
    validate_finite(initial_value, "initial_value");
    validate_nonnegative(duration, "duration");
    validate_nonempty_function(drift, "drift");
    validate_nonempty_function(diffusion, "diffusion");
    validate_nonempty_function(diffusion_derivative, "diffusion_derivative");

    SdePath result;
    result.times = make_time_grid(steps, duration);
    result.values.resize(steps + 1);
    result.values[0] = initial_value;

    const auto normals = standard_normal_samples(steps, seed);
    const double dt = duration / static_cast<double>(steps);
    const double sqrt_dt = std::sqrt(dt);

    for (std::size_t i = 0; i < steps; ++i) {
        const double time = result.times[i];
        const double state = result.values[i];
        const double drift_value = drift(time, state);
        const double diffusion_value = diffusion(time, state);
        const double derivative_value = diffusion_derivative(time, state);
        validate_finite(drift_value, "drift callback result");
        validate_finite(diffusion_value, "diffusion callback result");
        validate_finite(derivative_value, "diffusion_derivative callback result");

        const double increment = sqrt_dt * normals[i];
        result.values[i + 1] = state + drift_value * dt +
            diffusion_value * increment +
            0.5 * diffusion_value * derivative_value *
                (increment * increment - dt);

        if (!std::isfinite(result.values[i + 1])) {
            throw std::overflow_error("Milstein scheme produced a non-finite value");
        }
    }
    return result;
}

std::vector<SdePath> simulate_sde_euler_maruyama_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    double initial_value,
    double duration,
    const DriftFunction& drift,
    const DiffusionFunction& diffusion) {
    if (path_count == 0) {
        throw std::invalid_argument("path_count must be greater than zero");
    }
    std::vector<SdePath> paths;
    paths.reserve(path_count);
    for (std::size_t path = 0; path < path_count; ++path) {
        paths.push_back(simulate_sde_euler_maruyama(
            steps, derive_random_walk_seed(seed, path), initial_value,
            duration, drift, diffusion));
    }
    return paths;
}

ParticleTransportPath simulate_particle_transport(
    std::size_t steps,
    std::uint64_t seed,
    const ParticleTransportOptions& options) {
    validate_step_count(steps);
    validate_particle_options(options);

    const std::size_t dimensions = options.initial_position.size();
    if (steps > std::numeric_limits<std::size_t>::max() / dimensions) {
        throw std::length_error("requested particle trajectory is too large");
    }

    const auto normals = standard_normal_samples(steps * dimensions, seed);
    ParticleTransportPath result;
    result.times.resize(steps + 1);
    result.positions.assign(steps + 1, VectorState(dimensions));
    result.positions[0] = options.initial_position;

    const double dt = options.time_step;
    const double diffusion_scale = options.diffusion * std::sqrt(dt);

    for (std::size_t step = 0; step < steps; ++step) {
        result.times[step] = static_cast<double>(step) * dt;
        for (std::size_t dimension = 0; dimension < dimensions; ++dimension) {
            const std::size_t index = step * dimensions + dimension;
            const double next = result.positions[step][dimension] +
                options.drift[dimension] * dt +
                diffusion_scale * normals[index];
            if (!std::isfinite(next)) {
                throw std::overflow_error("particle transport produced a non-finite position");
            }
            result.positions[step + 1][dimension] = next;
        }
    }
    result.times.back() = static_cast<double>(steps) * dt;
    return result;
}

std::vector<ParticleTransportPath> simulate_particle_transport_batch(
    std::size_t path_count,
    std::size_t steps,
    std::uint64_t seed,
    const ParticleTransportOptions& options) {
    if (path_count == 0) {
        throw std::invalid_argument("path_count must be greater than zero");
    }
    std::vector<ParticleTransportPath> paths;
    paths.reserve(path_count);
    for (std::size_t path = 0; path < path_count; ++path) {
        paths.push_back(simulate_particle_transport(
            steps, derive_random_walk_seed(seed, path), options));
    }
    return paths;
}

}
