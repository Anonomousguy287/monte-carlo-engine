#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "montecarlo/estimators.hpp"
#include "montecarlo/random.hpp"
#include "montecarlo/sampling.hpp"
#include "montecarlo/variance_reduction.hpp"
#include "montecarlo/control_variates.hpp"
#include "montecarlo/importance_sampling.hpp"
#include "montecarlo/statistics.hpp"
#include "montecarlo/importance_diagnostics.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_core, module) {
    module.doc() = "Native C++ functions for the Monte Carlo engine";

    module.def(
        "uniform_samples",
        &montecarlo::uniform_samples,
        py::arg("count"),
        py::arg("seed") = 0,
        "Generate count uniform random numbers between 0 and 1."
    );

    module.def(
        "estimate_mean",
        &montecarlo::estimate_mean,
        py::arg("values"),
        "Calculate the arithmetic mean of a sequence of values."
    );

    module.def(
        "estimate_pi",
        &montecarlo::estimate_pi,
        py::arg("samples"),
        py::arg("seed") = 0,
        "Estimate pi using a Monte Carlo simulation."
    );

    module.def(
        "antithetic_samples",
        &montecarlo::antithetic_samples,
        py::arg("count"),
        py::arg("seed") = 0,
        "Generate uniform antithetic sample pairs."
    );

    module.def(
        "estimate_mean_antithetic",
        &montecarlo::estimate_mean_antithetic,
        py::arg("values"),
        "Estimate the mean from paired antithetic observations."
    );

    module.def(
        "estimate_control_variate",
        &montecarlo::estimate_control_variate,
        py::arg("values"),
        py::arg("control_values"),
        py::arg("known_control_mean"),
        py::arg("beta"),
        "Estimate a mean using the control variates method."
    );

    module.def(
        "estimate_importance_sampling",
        &montecarlo::estimate_importance_sampling,
        py::arg("values"),
        py::arg("importance_weights"),
        "Estimate an expectation using importance sampling weights."
    );

    module.def(
        "sample_variance",
        &montecarlo::sample_variance,
        py::arg("values"),
        "Calculate the sample variance using Welford's algorithm."
    );

    module.def(
        "standard_error",
        &montecarlo::standard_error,
        py::arg("values"),
        "Calculate the standard error of the sample mean."
    );

    module.def(
        "confidence_interval",
        &montecarlo::confidence_interval,
        py::arg("values"),
        py::arg("z_score"),
        "Calculate a confidence interval using a supplied z-score."
    );
    
    module.def(
        "effective_sample_size",
        &montecarlo::effective_sample_size,
        py::arg("importance_weights"),
        "Calculate the effective sample size of importance weights."
    );

    module.def(
        "max_normalised_weight",
        &montecarlo::max_normalised_weight,
        py::arg("importance_weights"),
        "Calculate the largest normalised importance weight."
    );

    module.def(
        "normalised_importance_weights",
        &montecarlo::normalised_importance_weights,
        py::arg("importance_weights"),
        "Return importance weights normalised to sum to one."
    );
}
