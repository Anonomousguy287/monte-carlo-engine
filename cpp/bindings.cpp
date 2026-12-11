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
#include "montecarlo/distributions.hpp"
#include "montecarlo/numerical_utils.hpp"
#include "montecarlo/convergence.hpp"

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

    py::class_<montecarlo::DistributionMoments>(module, "DistributionMoments")
    .def_readonly("mean", &montecarlo::DistributionMoments::mean)
    .def_readonly("variance", &montecarlo::DistributionMoments::variance)
    .def_readonly("skewness", &montecarlo::DistributionMoments::skewness)
    .def_readonly("excess_kurtosis", &montecarlo::DistributionMoments::excess_kurtosis);

    module.def("uniform_pdf", &montecarlo::uniform_pdf);
    module.def("uniform_cdf", &montecarlo::uniform_cdf);
    module.def("uniform_moments", &montecarlo::uniform_moments);

    module.def("normal_pdf", &montecarlo::normal_pdf);
    module.def("normal_cdf", &montecarlo::normal_cdf);
    module.def("normal_moments", &montecarlo::normal_moments);

    module.def("exponential_pdf", &montecarlo::exponential_pdf);
    module.def("exponential_cdf", &montecarlo::exponential_cdf);
    module.def("exponential_moments", &montecarlo::exponential_moments);

    module.def("gamma_pdf", &montecarlo::gamma_pdf);
    module.def("gamma_cdf", &montecarlo::gamma_cdf);
    module.def("gamma_moments", &montecarlo::gamma_moments);

    module.def("beta_pdf", &montecarlo::beta_pdf);
    module.def("beta_cdf", &montecarlo::beta_cdf);
    module.def("beta_moments", &montecarlo::beta_moments);

    module.def("lognormal_pdf", &montecarlo::lognormal_pdf);
    module.def("lognormal_cdf", &montecarlo::lognormal_cdf);
    module.def("lognormal_moments", &montecarlo::lognormal_moments);

    module.def("weibull_pdf", &montecarlo::weibull_pdf);
    module.def("weibull_cdf", &montecarlo::weibull_cdf);
    module.def("weibull_moments", &montecarlo::weibull_moments);

    module.def("chi_squared_pdf", &montecarlo::chi_squared_pdf);
    module.def("chi_squared_cdf", &montecarlo::chi_squared_cdf);
    module.def("chi_squared_moments", &montecarlo::chi_squared_moments);

    module.def("student_t_pdf", &montecarlo::student_t_pdf);
    module.def("student_t_cdf", &montecarlo::student_t_cdf);
    module.def("student_t_moments", &montecarlo::student_t_moments);

    module.def("binomial_pmf", &montecarlo::binomial_pmf);
    module.def("poisson_pmf", &montecarlo::poisson_pmf);

    module.def("all_finite", &montecarlo::all_finite);
    module.def("compensated_sum", &montecarlo::compensated_sum);
    module.def("compensated_mean", &montecarlo::compensated_mean);

    py::class_<montecarlo::ConvergencePoint>(module, "ConvergencePoint")
    .def_readonly("sample_size", &montecarlo::ConvergencePoint::sample_size)
    .def_readonly("estimate", &montecarlo::ConvergencePoint::estimate)
    .def_readonly("standard_error", &montecarlo::ConvergencePoint::standard_error)
    .def_readonly("confidence_lower", &montecarlo::ConvergencePoint::confidence_lower)
    .def_readonly("confidence_upper", &montecarlo::ConvergencePoint::confidence_upper);

    module.def(
        "convergence_history",
        &montecarlo::convergence_history,
        py::arg("values"),
        py::arg("checkpoints"),
        py::arg("z_score")
    );

    module.def(
        "estimate_convergence_rate",
        &montecarlo::estimate_convergence_rate,
        py::arg("sample_sizes"),
        py::arg("errors")
    );
}
