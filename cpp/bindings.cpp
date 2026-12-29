#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include <cstddef>
#include <cstdint>

#include "montecarlo/estimators.hpp"
#include "montecarlo/random.hpp"
#include "montecarlo/sampling.hpp"
#include "montecarlo/variance_reduction.hpp"
#include "montecarlo/control_variates.hpp"
#include "montecarlo/importance_sampling.hpp"
#include "montecarlo/statistics.hpp"
#include "montecarlo/importance_diagnostics.hpp"
#include "montecarlo/distributions.hpp"
#include "montecarlo/numerical_utils.hpp"
#include "montecarlo/convergence.hpp"
#include "montecarlo/parallel.hpp"
#include "montecarlo/random_walks.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_core, module) {
    module.doc() = "Native C++ functions for the Monte Carlo engine";

    
    // Random number generation

    py::class_<montecarlo::RandomNumberGenerator>(
        module,
        "RandomNumberGenerator"
    )
        .def(
            py::init<std::uint64_t>(),
            py::arg("seed")
        )
        .def("seed", &montecarlo::RandomNumberGenerator::seed)
        .def("reseed", &montecarlo::RandomNumberGenerator::reseed)
        .def("uniform",
            py::overload_cast<>(
                &montecarlo::RandomNumberGenerator::uniform
            )
        )
        .def("uniform",
            py::overload_cast<double, double>(
                &montecarlo::RandomNumberGenerator::uniform
            ),
            py::arg("lower"),
            py::arg("upper")
        )
        .def(
            "uniform_integer",
            &montecarlo::RandomNumberGenerator::uniform_integer,
            py::arg("lower"),
            py::arg("upper")
        )
        .def(
            "uniform_samples",
            &montecarlo::RandomNumberGenerator::uniform_samples,
            py::arg("count")
        )
        .def(
            "uniform_integer_samples",
            &montecarlo::RandomNumberGenerator::uniform_integer_samples,
            py::arg("count"),
            py::arg("lower"),
            py::arg("upper")
        )
        .def(
            "sample_indices",
            &montecarlo::RandomNumberGenerator::sample_indices,
            py::arg("population_size"),
            py::arg("sample_size")
        )
        .def(
            "permutation",
            &montecarlo::RandomNumberGenerator::permutation,
            py::arg("size")
        )
        .def(
            "shuffle_doubles",
            [](montecarlo::RandomNumberGenerator& rng,
               std::vector<double> values) {
                rng.shuffle(values);
                return values;
            },
            py::arg("values")
        )
        .def(
            "shuffle_integers",
            [](montecarlo::RandomNumberGenerator& rng,
               std::vector<std::int64_t> values) {
                rng.shuffle(values);
                return values;
            },
            py::arg("values")
        )
        .def(
            "save_state",
            &montecarlo::RandomNumberGenerator::save_state
        )
        .def(
            "restore_state",
            &montecarlo::RandomNumberGenerator::restore_state,
            py::arg("state")
        );

    module.def(
        "derive_stream_seed",
        &montecarlo::derive_stream_seed,
        py::arg("master_seed"),
        py::arg("stream_id")
    );

    py::class_<montecarlo::RandomStreamManager>(
        module,
        "RandomStreamManager"
    )
        .def(
            py::init<std::uint64_t>(),
            py::arg("master_seed")
        )
        .def(
            "master_seed",
            &montecarlo::RandomStreamManager::master_seed
        )
        .def(
            "seed_for",
            &montecarlo::RandomStreamManager::seed_for,
            py::arg("stream_id")
        )
        .def(
            "create_stream",
            &montecarlo::RandomStreamManager::create_stream,
            py::arg("stream_id")
        )
        .def(
            "create_streams",
            &montecarlo::RandomStreamManager::create_streams,
            py::arg("count")
        );

    // Sampling methods

    module.def(
        "uniform_samples",
        py::overload_cast<
            std::size_t,
            double,
            double,
            montecarlo::RandomNumberGenerator&
        >(&montecarlo::uniform_samples),
        py::arg("count"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("generator")
    );

    module.def(
        "uniform_samples",
        py::overload_cast<
            std::size_t,
            double,
            double,
            std::uint64_t
        >(&montecarlo::uniform_samples),
        py::arg("count"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "normal_samples",
        py::overload_cast<
            std::size_t,
            double,
            double,
            montecarlo::RandomNumberGenerator&
        >(&montecarlo::normal_samples),
        py::arg("count"),
        py::arg("mean"),
        py::arg("standard_deviation"),
        py::arg("generator")
    );

    module.def(
        "normal_samples",
        py::overload_cast<
            std::size_t,
            double,
            double,
            std::uint64_t
        >(&montecarlo::normal_samples),
        py::arg("count"),
        py::arg("mean"),
        py::arg("standard_deviation"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "exponential_samples",
        py::overload_cast<
            std::size_t,
            double,
            montecarlo::RandomNumberGenerator&
        >(&montecarlo::exponential_samples),
        py::arg("count"),
        py::arg("rate"),
        py::arg("generator")
    );

    module.def(
        "exponential_samples",
        py::overload_cast<
            std::size_t,
            double,
            std::uint64_t
        >(&montecarlo::exponential_samples),
        py::arg("count"),
        py::arg("rate"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "binomial_samples",
        &montecarlo::binomial_samples,
        py::arg("count"),
        py::arg("trials"),
        py::arg("probability"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "poisson_samples",
        &montecarlo::poisson_samples,
        py::arg("count"),
        py::arg("rate"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "inverse_transform_sample",
        &montecarlo::inverse_transform_sample,
        py::arg("generator"),
        py::arg("inverse_cdf")
    );

    module.def(
        "inverse_transform_samples",
        &montecarlo::inverse_transform_samples,
        py::arg("count"),
        py::arg("inverse_cdf"),
        py::arg("seed")
    );


    // Sampling without replacement

    module.def(
        "sample_without_replacement",
        [](const std::vector<double>& population,
           std::size_t sample_size,
           montecarlo::RandomNumberGenerator& generator) {
            return montecarlo::sample_without_replacement(
                population,
                sample_size,
                generator
            );
        },
        py::arg("population"),
        py::arg("sample_size"),
        py::arg("generator")
    );

    module.def(
        "sample_without_replacement_integers",
        [](const std::vector<std::int64_t>& population,
           std::size_t sample_size,
           montecarlo::RandomNumberGenerator& generator) {
            return montecarlo::sample_without_replacement(
                population,
                sample_size,
                generator
            );
        },
        py::arg("population"),
        py::arg("sample_size"),
        py::arg("generator")
    );

    // Multidimensional sampling

    module.def(
        "multidimensional_uniform_samples",
        py::overload_cast<
            std::size_t,
            std::size_t,
            double,
            double,
            montecarlo::RandomNumberGenerator&
        >(&montecarlo::multidimensional_uniform_samples),
        py::arg("count"),
        py::arg("dimensions"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("generator")
    );

    module.def(
        "multidimensional_uniform_samples",
        py::overload_cast<
            std::size_t,
            std::size_t,
            double,
            double,
            std::uint64_t
        >(&montecarlo::multidimensional_uniform_samples),
        py::arg("count"),
        py::arg("dimensions"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "rejection_samples",
        &montecarlo::rejection_samples,
        py::arg("count"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("max_density"),
        py::arg("density"),
        py::arg("seed")
    );

    // Weighted sampling

    module.def(
        "weighted_sample_indices",
        py::overload_cast<
            const std::vector<double>&,
            std::size_t,
            montecarlo::RandomNumberGenerator&
        >(&montecarlo::weighted_sample_indices),
        py::arg("weights"),
        py::arg("sample_size"),
        py::arg("generator")
    );

    module.def(
        "weighted_sample_indices",
        py::overload_cast<
            const std::vector<double>&,
            std::size_t,
            std::uint64_t
        >(&montecarlo::weighted_sample_indices),
        py::arg("weights"),
        py::arg("sample_size"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Stratified sampling

    module.def(
        "stratified_samples",
        py::overload_cast<
            std::size_t,
            double,
            double,
            montecarlo::RandomNumberGenerator&
        >(&montecarlo::stratified_samples),
        py::arg("count"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("generator")
    );

    module.def(
        "stratified_samples",
        py::overload_cast<
            std::size_t,
            double,
            double,
            std::uint64_t
        >(&montecarlo::stratified_samples),
        py::arg("count"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Multivariate normal sampling

    module.def(
        "multivariate_normal_samples",
        &montecarlo::multivariate_normal_samples,
        py::arg("count"),
        py::arg("mean"),
        py::arg("covariance"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Parallel processing configuration

    py::class_<montecarlo::ParallelOptions>(
        module,
        "ParallelOptions"
    )
        .def(py::init<>())
        .def_readwrite(
            "thread_count",
            &montecarlo::ParallelOptions::thread_count
        )
        .def_readwrite(
            "chunk_size",
            &montecarlo::ParallelOptions::chunk_size
        )
        .def_readwrite(
            "seed",
            &montecarlo::ParallelOptions::seed
        );

    py::class_<montecarlo::WorkRange>(
        module,
        "WorkRange"
    )
        .def_readonly("begin", &montecarlo::WorkRange::begin)
        .def_readonly("end", &montecarlo::WorkRange::end)
        .def("size", &montecarlo::WorkRange::size)
        .def("empty", &montecarlo::WorkRange::empty);

    // Thread configuration and work distribution

    module.def(
        "default_thread_count",
        &montecarlo::default_thread_count
    );

    module.def(
        "resolve_thread_count",
        &montecarlo::resolve_thread_count,
        py::arg("requested")
    );

    module.def(
        "make_work_ranges",
        &montecarlo::make_work_ranges,
        py::arg("item_count"),
        py::arg("chunk_size")
    );

    module.def(
        "automatic_chunk_size",
        &montecarlo::automatic_chunk_size,
        py::arg("item_count"),
        py::arg("thread_count")
    );

    module.def(
        "derive_seed",
        &montecarlo::derive_seed,
        py::arg("master_seed"),
        py::arg("stream_id")
    );

    // Parallel random sampling

    module.def(
        "parallel_uniform_samples",
        &montecarlo::parallel_uniform_samples,
        py::arg("count"),
        py::arg("seed"),
        py::arg("options") = montecarlo::ParallelOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "parallel_normal_samples",
        &montecarlo::parallel_normal_samples,
        py::arg("count"),
        py::arg("mean"),
        py::arg("standard_deviation"),
        py::arg("seed"),
        py::arg("options") = montecarlo::ParallelOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    // Parallel estimators

    module.def(
        "parallel_estimate_mean",
        [](
            py::array_t<double, py::array::c_style | py::array::forcecast> values,
            const montecarlo::ParallelOptions& options
        ) {
            if (values.ndim() != 1) {
                throw py::value_error(
                    "values must be a one-dimensional array."
                );
            }

            const auto buffer = values.request();
            const auto* data = static_cast<const double*>(buffer.ptr);
            const std::size_t size =
                static_cast<std::size_t>(buffer.shape[0]);

            py::gil_scoped_release release;

            return montecarlo::parallel_estimate_mean(
                data,
                size,
                options
            );
        },
        py::arg("values"),
        py::arg("options") = montecarlo::ParallelOptions{}
    );

    module.def(
        "parallel_estimate_pi",
        &montecarlo::parallel_estimate_pi,
        py::arg("sample_count"),
        py::arg("seed"),
        py::arg("options") = montecarlo::ParallelOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    // Random walks and stochastic processes

    // Option structures

    py::class_<montecarlo::RandomWalkOptions>(
        module,
        "RandomWalkOptions"
    )
        .def(py::init<>())
        .def_readwrite(
            "initial_position",
            &montecarlo::RandomWalkOptions::initial_position
        )
        .def_readwrite(
            "step_size",
            &montecarlo::RandomWalkOptions::step_size
        )
        .def_readwrite(
            "probability_up",
            &montecarlo::RandomWalkOptions::probability_up
        );

    py::class_<montecarlo::BrownianOptions>(
        module,
        "BrownianOptions"
    )
        .def(py::init<>())
        .def_readwrite(
            "initial_value",
            &montecarlo::BrownianOptions::initial_value
        )
        .def_readwrite(
            "duration",
            &montecarlo::BrownianOptions::duration
        )
        .def_readwrite(
            "volatility",
            &montecarlo::BrownianOptions::volatility
        );

    py::class_<montecarlo::GeometricBrownianOptions>(
        module,
        "GeometricBrownianOptions"
    )
        .def(py::init<>())
        .def_readwrite(
            "initial_value",
            &montecarlo::GeometricBrownianOptions::initial_value
        )
        .def_readwrite(
            "drift",
            &montecarlo::GeometricBrownianOptions::drift
        )
        .def_readwrite(
            "volatility",
            &montecarlo::GeometricBrownianOptions::volatility
        )
        .def_readwrite(
            "duration",
            &montecarlo::GeometricBrownianOptions::duration
        );

    py::class_<montecarlo::ParticleTransportOptions>(
        module,
        "ParticleTransportOptions"
    )
        .def(py::init<>())
        .def_readwrite(
            "initial_position",
            &montecarlo::ParticleTransportOptions::initial_position
        )
        .def_readwrite(
            "drift",
            &montecarlo::ParticleTransportOptions::drift
        )
        .def_readwrite(
            "diffusion",
            &montecarlo::ParticleTransportOptions::diffusion
        )
        .def_readwrite(
            "time_step",
            &montecarlo::ParticleTransportOptions::time_step
        );

    // Path/result structures

    py::class_<montecarlo::BrownianPath>(
        module,
        "BrownianPath"
    )
        .def_readonly("times", &montecarlo::BrownianPath::times)
        .def_readonly("values", &montecarlo::BrownianPath::values);

    py::class_<montecarlo::GeometricBrownianPath>(
        module,
        "GeometricBrownianPath"
    )
        .def_readonly(
            "times",
            &montecarlo::GeometricBrownianPath::times
        )
        .def_readonly(
            "values",
            &montecarlo::GeometricBrownianPath::values
        );

    py::class_<montecarlo::SdePath>(
        module,
        "SdePath"
    )
        .def_readonly("times", &montecarlo::SdePath::times)
        .def_readonly("values", &montecarlo::SdePath::values);

    py::class_<montecarlo::ParticleTransportPath>(
        module,
        "ParticleTransportPath"
    )
        .def_readonly(
            "times",
            &montecarlo::ParticleTransportPath::times
        )
        .def_readonly(
            "positions",
            &montecarlo::ParticleTransportPath::positions
        );

    // Independent random seeds

    module.def(
        "derive_random_walk_seed",
        &montecarlo::derive_random_walk_seed,
        py::arg("master_seed"),
        py::arg("stream_id")
    );

    // One-dimensional random walks

    module.def(
        "simulate_random_walk_1d",
        &montecarlo::simulate_random_walk_1d,
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options") = montecarlo::RandomWalkOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "simulate_random_walk_multidimensional",
        &montecarlo::simulate_random_walk_multidimensional,
        py::arg("steps"),
        py::arg("dimensions"),
        py::arg("seed"),
        py::arg("initial_position") = 0.0,
        py::arg("step_size") = 1.0,
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "simulate_random_walk_1d_batch",
        &montecarlo::simulate_random_walk_1d_batch,
        py::arg("path_count"),
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options") = montecarlo::RandomWalkOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "simulate_random_walk_multidimensional_batch",
        &montecarlo::simulate_random_walk_multidimensional_batch,
        py::arg("path_count"),
        py::arg("steps"),
        py::arg("dimensions"),
        py::arg("seed"),
        py::arg("initial_position") = 0.0,
        py::arg("step_size") = 1.0,
        py::call_guard<py::gil_scoped_release>()
    );

    // Brownian motion

    module.def(
        "simulate_brownian_motion",
        &montecarlo::simulate_brownian_motion,
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options") = montecarlo::BrownianOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "simulate_brownian_motion_batch",
        &montecarlo::simulate_brownian_motion_batch,
        py::arg("path_count"),
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options") = montecarlo::BrownianOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    // Geometric Brownian motion

    module.def(
        "simulate_geometric_brownian_motion",
        &montecarlo::simulate_geometric_brownian_motion,
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options") = montecarlo::GeometricBrownianOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "simulate_geometric_brownian_motion_batch",
        &montecarlo::simulate_geometric_brownian_motion_batch,
        py::arg("path_count"),
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options") = montecarlo::GeometricBrownianOptions{},
        py::call_guard<py::gil_scoped_release>()
    );

    // Stochastic differential equations
    // Keep the GIL held because these functions invoke Python callbacks.

    module.def(
        "simulate_sde_euler_maruyama",
        &montecarlo::simulate_sde_euler_maruyama,
        py::arg("steps"),
        py::arg("seed"),
        py::arg("initial_value"),
        py::arg("duration"),
        py::arg("drift"),
        py::arg("diffusion")
    );

    module.def(
        "simulate_sde_milstein",
        &montecarlo::simulate_sde_milstein,
        py::arg("steps"),
        py::arg("seed"),
        py::arg("initial_value"),
        py::arg("duration"),
        py::arg("drift"),
        py::arg("diffusion"),
        py::arg("diffusion_derivative")
    );

    module.def(
        "simulate_sde_euler_maruyama_batch",
        &montecarlo::simulate_sde_euler_maruyama_batch,
        py::arg("path_count"),
        py::arg("steps"),
        py::arg("seed"),
        py::arg("initial_value"),
        py::arg("duration"),
        py::arg("drift"),
        py::arg("diffusion")
    );

    // Particle transport

    module.def(
        "simulate_particle_transport",
        &montecarlo::simulate_particle_transport,
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "simulate_particle_transport_batch",
        &montecarlo::simulate_particle_transport_batch,
        py::arg("path_count"),
        py::arg("steps"),
        py::arg("seed"),
        py::arg("options"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Estimators

    py::class_<montecarlo::ConfidenceInterval>(
        module,
        "ConfidenceInterval"
    )
        .def_readonly("lower", &montecarlo::ConfidenceInterval::lower)
        .def_readonly("upper", &montecarlo::ConfidenceInterval::upper);

    py::class_<montecarlo::SequentialEstimate>(
        module,
        "SequentialEstimate"
    )
        .def_readonly(
            "estimate",
            &montecarlo::SequentialEstimate::estimate
        )
        .def_readonly(
            "standard_error",
            &montecarlo::SequentialEstimate::standard_error
        )
        .def_readonly(
            "confidence_interval",
            &montecarlo::SequentialEstimate::confidence_interval
        )
        .def_readonly(
            "samples_used",
            &montecarlo::SequentialEstimate::samples_used
        )
        .def_readonly(
            "converged",
            &montecarlo::SequentialEstimate::converged
        );

    // Basic estimators

    module.def(
        "estimate_mean",
        &montecarlo::estimate_mean,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_pi",
        &montecarlo::estimate_pi,
        py::arg("samples"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_expected_value",
        &montecarlo::estimate_expected_value,
        py::arg("sampled_values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_probability_of_event",
        &montecarlo::estimate_probability_of_event,
        py::arg("outcomes"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Numerical integration
    // GIL remains held because these functions invoke Python callbacks.

    module.def(
        "estimate_integral",
        &montecarlo::estimate_integral,
        py::arg("function"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("samples"),
        py::arg("seed")
    );

    module.def(
        "estimate_multidimensional_integral",
        &montecarlo::estimate_multidimensional_integral,
        py::arg("function"),
        py::arg("lower"),
        py::arg("upper"),
        py::arg("samples"),
        py::arg("seed")
    );

    // Statistical estimators

    module.def(
        "estimate_sample_variance",
        &montecarlo::estimate_sample_variance,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_standard_deviation",
        &montecarlo::estimate_standard_deviation,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_standard_error",
        &montecarlo::estimate_standard_error,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_confidence_interval",
        &montecarlo::estimate_confidence_interval,
        py::arg("values"),
        py::arg("z_score"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Relationships between variables

    module.def(
        "estimate_covariance",
        &montecarlo::estimate_covariance,
        py::arg("first"),
        py::arg("second"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_correlation",
        &montecarlo::estimate_correlation,
        py::arg("first"),
        py::arg("second"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_weighted_mean",
        &montecarlo::estimate_weighted_mean,
        py::arg("values"),
        py::arg("weights"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Distribution summaries

    module.def(
        "estimate_quantile",
        &montecarlo::estimate_quantile,
        py::arg("values"),
        py::arg("probability"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_median",
        &montecarlo::estimate_median,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_batch_means",
        &montecarlo::estimate_batch_means,
        py::arg("values"),
        py::arg("batch_size"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Sequential estimation
    // GIL remains held because the sampler can be a Python callback.

    module.def(
        "estimate_sequentially",
        &montecarlo::estimate_sequentially,
        py::arg("sampler"),
        py::arg("target_half_width"),
        py::arg("z_score"),
        py::arg("batch_size"),
        py::arg("maximum_samples"),
        py::arg("seed")
    );

    // Variance reduction: antithetic sampling
    module.def(
        "antithetic_samples",
        &montecarlo::antithetic_samples,
        py::arg("count"),
        py::arg("seed"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_mean_antithetic",
        &montecarlo::estimate_mean_antithetic,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Control variates
    module.def(
        "estimate_optimal_control_beta",
        &montecarlo::estimate_optimal_control_beta,
        py::arg("values"),
        py::arg("control_values"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Importance weights
    module.def(
        "calculate_importance_weights",
        &montecarlo::calculate_importance_weights,
        py::arg("target_densities"),
        py::arg("proposal_densities"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "normalise_importance_weights",
        &montecarlo::normalise_importance_weights,
        py::arg("weights"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "maximum_normalised_weight",
        &montecarlo::maximum_normalised_weight,
        py::arg("weights"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Common random numbers
    module.def(
        "common_random_number_differences",
        &montecarlo::common_random_number_differences,
        py::arg("first"),
        py::arg("second"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_common_random_number_difference",
        &montecarlo::estimate_common_random_number_difference,
        py::arg("first"),
        py::arg("second"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_control_variate",
        &montecarlo::estimate_control_variate,
        py::arg("values"),
        py::arg("control_values"),
        py::arg("known_control_mean"),
        py::arg("beta"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "estimate_importance_sampling",
        &montecarlo::estimate_importance_sampling,
        py::arg("values"),
        py::arg("importance_weights"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Online statistics

    py::class_<montecarlo::OnlineStatistics>(module, "OnlineStatistics")
        .def(py::init<>())

        .def(
            "add",
            &montecarlo::OnlineStatistics::add,
            py::arg("value")
        )
        .def(
            "count",
            &montecarlo::OnlineStatistics::count
        )
        .def(
            "mean",
            &montecarlo::OnlineStatistics::mean
        )
        .def(
            "population_variance",
            &montecarlo::OnlineStatistics::population_variance
        )
        .def(
            "sample_variance",
            &montecarlo::OnlineStatistics::sample_variance
        )
        .def(
            "sample_standard_deviation",
            &montecarlo::OnlineStatistics::sample_standard_deviation
        )
        .def(
            "standard_error",
            &montecarlo::OnlineStatistics::standard_error
        )
        .def(
            "skewness",
            &montecarlo::OnlineStatistics::skewness
        )
        .def(
            "excess_kurtosis",
            &montecarlo::OnlineStatistics::excess_kurtosis
        );

    // Standalone statistics functions.
    // The statistics_ prefix avoids collisions with estimator bindings.

    module.def(
        "statistics_population_variance",
        &montecarlo::population_variance,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_sample_variance",
        &montecarlo::sample_variance,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_sample_standard_deviation",
        &montecarlo::sample_standard_deviation,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_standard_error",
        &montecarlo::standard_error,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_confidence_interval",
        &montecarlo::confidence_interval,
        py::arg("values"),
        py::arg("z_score"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_covariance",
        &montecarlo::covariance,
        py::arg("first"),
        py::arg("second"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_correlation",
        &montecarlo::correlation,
        py::arg("first"),
        py::arg("second"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_quantile",
        &montecarlo::quantile,
        py::arg("values"),
        py::arg("probability"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_median",
        &montecarlo::median,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_percentile",
        &montecarlo::percentile,
        py::arg("values"),
        py::arg("percentile_value"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_skewness",
        &montecarlo::skewness,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "statistics_excess_kurtosis",
        &montecarlo::excess_kurtosis,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Importance diagnostics

    module.def(
        "importance_effective_sample_size",
        &montecarlo::effective_sample_size,
        py::arg("importance_weights"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "importance_max_normalised_weight",
        &montecarlo::max_normalised_weight,
        py::arg("importance_weights"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "importance_normalised_weights",
        &montecarlo::normalised_importance_weights,
        py::arg("importance_weights"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Distribution moments
    py::class_<montecarlo::DistributionMoments>(module, "DistributionMoments")
        .def_readonly("mean", &montecarlo::DistributionMoments::mean)
        .def_readonly("variance", &montecarlo::DistributionMoments::variance)
        .def_readonly("skewness", &montecarlo::DistributionMoments::skewness)
        .def_readonly("excess_kurtosis", &montecarlo::DistributionMoments::excess_kurtosis);

    // Uniform distribution
    module.def("uniform_pdf", &montecarlo::uniform_pdf,
        py::arg("x"), py::arg("lower"), py::arg("upper"),
        py::call_guard<py::gil_scoped_release>());
    module.def("uniform_cdf", &montecarlo::uniform_cdf,
        py::arg("x"), py::arg("lower"), py::arg("upper"),
        py::call_guard<py::gil_scoped_release>());
    module.def("uniform_moments", &montecarlo::uniform_moments,
        py::arg("lower"), py::arg("upper"),
        py::call_guard<py::gil_scoped_release>());

    // Normal distribution
    module.def("normal_pdf", &montecarlo::normal_pdf,
        py::arg("x"), py::arg("mean"), py::arg("standard_deviation"),
        py::call_guard<py::gil_scoped_release>());
    module.def("normal_cdf", &montecarlo::normal_cdf,
        py::arg("x"), py::arg("mean"), py::arg("standard_deviation"),
        py::call_guard<py::gil_scoped_release>());
    module.def("normal_moments", &montecarlo::normal_moments,
        py::arg("mean"), py::arg("standard_deviation"),
        py::call_guard<py::gil_scoped_release>());

    // Exponential distribution
    module.def("exponential_pdf", &montecarlo::exponential_pdf,
        py::arg("x"), py::arg("rate"),
        py::call_guard<py::gil_scoped_release>());
    module.def("exponential_cdf", &montecarlo::exponential_cdf,
        py::arg("x"), py::arg("rate"),
        py::call_guard<py::gil_scoped_release>());
    module.def("exponential_moments", &montecarlo::exponential_moments,
        py::arg("rate"),
        py::call_guard<py::gil_scoped_release>());

    // Gamma distribution
    module.def("gamma_pdf", &montecarlo::gamma_pdf,
        py::arg("x"), py::arg("shape"), py::arg("scale"),
        py::call_guard<py::gil_scoped_release>());
    module.def("gamma_cdf", &montecarlo::gamma_cdf,
        py::arg("x"), py::arg("shape"), py::arg("scale"),
        py::call_guard<py::gil_scoped_release>());
    module.def("gamma_moments", &montecarlo::gamma_moments,
        py::arg("shape"), py::arg("scale"),
        py::call_guard<py::gil_scoped_release>());

    // Beta distribution
    module.def("beta_pdf", &montecarlo::beta_pdf,
        py::arg("x"), py::arg("alpha"), py::arg("beta"),
        py::call_guard<py::gil_scoped_release>());
    module.def("beta_cdf", &montecarlo::beta_cdf,
        py::arg("x"), py::arg("alpha"), py::arg("beta"),
        py::call_guard<py::gil_scoped_release>());
    module.def("beta_moments", &montecarlo::beta_moments,
        py::arg("alpha"), py::arg("beta"),
        py::call_guard<py::gil_scoped_release>());

    // Lognormal distribution
    module.def("lognormal_pdf", &montecarlo::lognormal_pdf,
        py::arg("x"), py::arg("log_mean"), py::arg("log_standard_deviation"),
        py::call_guard<py::gil_scoped_release>());
    module.def("lognormal_cdf", &montecarlo::lognormal_cdf,
        py::arg("x"), py::arg("log_mean"), py::arg("log_standard_deviation"),
        py::call_guard<py::gil_scoped_release>());
    module.def("lognormal_moments", &montecarlo::lognormal_moments,
        py::arg("log_mean"), py::arg("log_standard_deviation"),
        py::call_guard<py::gil_scoped_release>());

    // Weibull distribution
    module.def("weibull_pdf", &montecarlo::weibull_pdf,
        py::arg("x"), py::arg("shape"), py::arg("scale"),
        py::call_guard<py::gil_scoped_release>());
    module.def("weibull_cdf", &montecarlo::weibull_cdf,
        py::arg("x"), py::arg("shape"), py::arg("scale"),
        py::call_guard<py::gil_scoped_release>());
    module.def("weibull_moments", &montecarlo::weibull_moments,
        py::arg("shape"), py::arg("scale"),
        py::call_guard<py::gil_scoped_release>());

    // Chi-squared distribution
    module.def("chi_squared_pdf", &montecarlo::chi_squared_pdf,
        py::arg("x"), py::arg("degrees_of_freedom"),
        py::call_guard<py::gil_scoped_release>());
    module.def("chi_squared_cdf", &montecarlo::chi_squared_cdf,
        py::arg("x"), py::arg("degrees_of_freedom"),
        py::call_guard<py::gil_scoped_release>());
    module.def("chi_squared_moments", &montecarlo::chi_squared_moments,
        py::arg("degrees_of_freedom"),
        py::call_guard<py::gil_scoped_release>());

    // Student's t distribution
    module.def("student_t_pdf", &montecarlo::student_t_pdf,
        py::arg("x"), py::arg("degrees_of_freedom"),
        py::call_guard<py::gil_scoped_release>());
    module.def("student_t_cdf", &montecarlo::student_t_cdf,
        py::arg("x"), py::arg("degrees_of_freedom"),
        py::call_guard<py::gil_scoped_release>());
    module.def("student_t_moments", &montecarlo::student_t_moments,
        py::arg("degrees_of_freedom"),
        py::call_guard<py::gil_scoped_release>());

    // Binomial distribution
    module.def("binomial_pmf", &montecarlo::binomial_pmf,
        py::arg("successes"), py::arg("trials"), py::arg("probability"),
        py::call_guard<py::gil_scoped_release>());
    module.def("binomial_cdf", &montecarlo::binomial_cdf,
        py::arg("successes"), py::arg("trials"), py::arg("probability"),
        py::call_guard<py::gil_scoped_release>());
    module.def("binomial_moments", &montecarlo::binomial_moments,
        py::arg("trials"), py::arg("probability"),
        py::call_guard<py::gil_scoped_release>());

    // Poisson distribution
    module.def("poisson_pmf", &montecarlo::poisson_pmf,
        py::arg("events"), py::arg("rate"),
        py::call_guard<py::gil_scoped_release>());
    module.def("poisson_cdf", &montecarlo::poisson_cdf,
        py::arg("events"), py::arg("rate"),
        py::call_guard<py::gil_scoped_release>());
    module.def("poisson_moments", &montecarlo::poisson_moments,
        py::arg("rate"),
        py::call_guard<py::gil_scoped_release>());

    // Numerical utilities

    module.def(
        "all_finite",
        &montecarlo::all_finite,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "validate_finite_values",
        &montecarlo::validate_finite_values,
        py::arg("values"),
        py::arg("parameter_name"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "compensated_sum",
        &montecarlo::compensated_sum,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "compensated_mean",
        &montecarlo::compensated_mean,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "validate_finite",
        &montecarlo::validate_finite,
        py::arg("value"),
        py::arg("parameter_name"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "validate_positive",
        &montecarlo::validate_positive,
        py::arg("value"),
        py::arg("parameter_name"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "validate_non_negative",
        &montecarlo::validate_non_negative,
        py::arg("value"),
        py::arg("parameter_name"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "validate_probability",
        &montecarlo::validate_probability,
        py::arg("value"),
        py::arg("parameter_name"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Convergence result structures

    py::class_<montecarlo::ConvergencePoint>(module, "ConvergencePoint")
        .def_readonly("sample_size", &montecarlo::ConvergencePoint::sample_size)
        .def_readonly("estimate", &montecarlo::ConvergencePoint::estimate)
        .def_readonly("standard_error", &montecarlo::ConvergencePoint::standard_error)
        .def_readonly("confidence_lower", &montecarlo::ConvergencePoint::confidence_lower)
        .def_readonly("confidence_upper", &montecarlo::ConvergencePoint::confidence_upper);

    py::class_<montecarlo::ErrorPoint>(module, "ErrorPoint")
        .def_readonly("sample_size", &montecarlo::ErrorPoint::sample_size)
        .def_readonly("error", &montecarlo::ErrorPoint::error);

    // Running histories

    module.def(
        "running_mean_history",
        &montecarlo::running_mean_history,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    module.def(
        "running_variance_history",
        &montecarlo::running_variance_history,
        py::arg("values"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Convergence history

    module.def(
        "convergence_history",
        &montecarlo::convergence_history,
        py::arg("values"),
        py::arg("checkpoints"),
        py::arg("z_score"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Error versus sample size

    module.def(
        "error_vs_sample_size",
        &montecarlo::error_vs_sample_size,
        py::arg("sample_sizes"),
        py::arg("errors"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Confidence interval widths

    module.def(
        "confidence_interval_widths",
        &montecarlo::confidence_interval_widths,
        py::arg("history"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Convergence rate

    module.def(
        "estimate_convergence_rate",
        &montecarlo::estimate_convergence_rate,
        py::arg("sample_sizes"),
        py::arg("errors"),
        py::call_guard<py::gil_scoped_release>()
    );

    // Repeatability

    module.def(
        "is_repeatable",
        &montecarlo::is_repeatable,
        py::arg("first"),
        py::arg("second"),
        py::arg("tolerance") = 0.0,
        py::call_guard<py::gil_scoped_release>()
    );

    // Precision-based stopping

    module.def(
        "precision_stopping_sample_size",
        &montecarlo::precision_stopping_sample_size,
        py::arg("values"),
        py::arg("z_score"),
        py::arg("target_half_width"),
        py::arg("minimum_samples") = 2,
        py::call_guard<py::gil_scoped_release>()
    );
    
}