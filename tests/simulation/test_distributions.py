"""Tests for continuous, discrete, and data-driven distributions."""
import math
import numpy as np
import pytest

import montecarlo._backend as backend
from montecarlo.simulation.distributions import (
    Beta,
    Binomial,
    ChiSquared,
    ContinuousDistribution,
    Distribution,
    Empirical,
    Exponential,
    Gamma,
    GaussianKDE,
    Lognormal,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentsT,
    Uniform,
    Weibull,
    DiscreteDistribution,
    _erf_vec,
    _incomplete_beta,
    _regularized_gamma_p,
    _regularized_gamma_q_cf,
)

# Base classes and shared sampling behaviour

def test_distribution_base_is_abstract():
    with pytest.raises(TypeError):
        Distribution()


def test_continuous_distribution_base_is_abstract():
    with pytest.raises(TypeError):
        ContinuousDistribution()


def test_discrete_distribution_base_is_abstract():
    with pytest.raises(TypeError):
        DiscreteDistribution()


@pytest.mark.parametrize(
    "distribution",
    [
        Uniform(),
        Normal(),
        Exponential(),
        Gamma(2.0),
        Beta(2.0, 3.0),
        Lognormal(),
        Weibull(2.0),
        ChiSquared(3.0),
        StudentsT(5.0),
        Binomial(10, 0.4),
        Poisson(3.0),
        Empirical(np.array([1.0, 2.0, 3.0])),
        GaussianKDE(np.array([1.0, 2.0, 3.0])),
    ],
)
def test_univariate_distribution_sample_shape_and_reproducibility(distribution):
    first = distribution.sample(20, rng=np.random.default_rng(123))
    second = distribution.sample(20, rng=np.random.default_rng(123))

    assert isinstance(first, np.ndarray)
    assert first.shape == (20,)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "distribution",
    [
        Uniform(),
        Normal(),
        Exponential(),
        Gamma(2.0),
        Beta(2.0, 3.0),
        Lognormal(),
        Weibull(2.0),
        ChiSquared(3.0),
        StudentsT(5.0),
        Binomial(10, 0.4),
        Poisson(3.0),
        Empirical(np.array([1.0, 2.0, 3.0])),
        GaussianKDE(np.array([1.0, 2.0, 3.0])),
    ],
)
def test_univariate_distribution_sample_support(distribution):
    samples = distribution.sample(500, rng=np.random.default_rng(321))
    assert np.all(np.isfinite(samples))

    if isinstance(distribution, (Uniform, Exponential, Gamma, Beta,
                                 Lognormal, Weibull, ChiSquared)):
        assert np.all(samples >= 0)
    if isinstance(distribution, Beta):
        assert np.all(samples <= 1)
    if isinstance(distribution, Uniform):
        assert np.all(samples >= distribution.low)
        assert np.all(samples <= distribution.high)
    if isinstance(distribution, Binomial):
        assert np.all((samples >= 0) & (samples <= distribution.n))
        assert np.all(samples == np.floor(samples))
    if isinstance(distribution, Poisson):
        assert np.all(samples >= 0)
        assert np.all(samples == np.floor(samples))

# Uniform

def test_uniform_pdf_cdf_and_moments():
    dist = Uniform(-2.0, 2.0)
    np.testing.assert_allclose(dist.pdf([-3, -2, 0, 2, 3]), [0, 0.25, 0.25, 0.25, 0])
    np.testing.assert_allclose(dist.cdf([-3, -2, 0, 2, 3]), [0, 0, 0.5, 1, 1])
    assert dist.mean == pytest.approx(0.0)
    assert dist.var == pytest.approx(4.0 / 3.0)


@pytest.mark.parametrize(
    "low, high",
    [(1.0, 1.0), (2.0, 1.0), (float("nan"), 1.0),
     (0.0, float("inf")), (-float("inf"), 1.0)],
)
def test_uniform_rejects_invalid_parameters(low, high):
    with pytest.raises(ValueError):
        Uniform(low, high)


def test_uniform_supports_tuple_sample_size():
    samples = Uniform().sample((2, 3), rng=np.random.default_rng(1))
    assert samples.shape == (2, 3)

# Normal

def test_normal_pdf_cdf_and_moments():
    dist = Normal(mu=2.0, sigma=3.0)
    assert dist.pdf(2.0) == pytest.approx(1.0 / (3.0 * math.sqrt(2 * math.pi)))
    np.testing.assert_allclose(dist.cdf([-100, 2, 100]), [0, 0.5, 1], atol=1e-12)
    assert dist.mean == 2.0
    assert dist.var == 9.0


@pytest.mark.parametrize(
    "mu, sigma",
    [(0.0, 0.0), (0.0, -1.0), (float("nan"), 1.0),
     (0.0, float("inf"))],
)
def test_normal_rejects_invalid_parameters(mu, sigma):
    with pytest.raises(ValueError):
        Normal(mu, sigma)


def test_normal_pdf_is_symmetric():
    dist = Normal()
    np.testing.assert_allclose(dist.pdf([-2, -1, 0, 1, 2]),
                               dist.pdf([2, 1, 0, -1, -2]))

# Exponential

def test_exponential_pdf_cdf_and_moments():
    dist = Exponential(scale=2.0)
    np.testing.assert_allclose(dist.pdf([-1, 0, 2]), [0, 0.5, math.exp(-1) / 2])
    np.testing.assert_allclose(dist.cdf([-1, 0, 2]), [0, 0, 1 - math.exp(-1)])
    assert dist.mean == 2.0
    assert dist.var == 4.0

@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_exponential_rejects_invalid_scale(scale):
    with pytest.raises(ValueError):
        Exponential(scale)

@pytest.mark.skipif(
    not backend.CPP_AVAILABLE,
    reason="C++ backend unavailable",
)
def test_poisson_pmf_handles_mixed_cpp_and_python_inputs():
    dist = Poisson(3.0, backend="cpp")
    values = np.array([0, 1, 2, 3, 4, 100, -1.5])

    expected = np.array([
        math.exp(-3),
        3 * math.exp(-3),
        9 / 2 * math.exp(-3),
        27 / 6 * math.exp(-3),
        81 / 24 * math.exp(-3),
        3**100 * math.exp(-3) / math.factorial(100),
        0.0,
    ])

    np.testing.assert_allclose(
        dist.pmf(values),
        expected,
        rtol=1e-10,
    )

# Gamma and Beta

def test_gamma_pdf_cdf_and_moments():
    dist = Gamma(shape=2.0, scale=3.0)
    assert dist.pdf(3.0) == pytest.approx(math.exp(-1) / 3.0)
    np.testing.assert_allclose(dist.cdf([-1, 0]), [0, 0])
    assert dist.cdf(3.0) == pytest.approx(1 - 2 * math.exp(-1))
    assert dist.mean == 6.0
    assert dist.var == 18.0


@pytest.mark.parametrize(
    "shape, scale",
    [(0, 1), (-1, 1), (1, 0), (1, -1),
     (float("nan"), 1), (1, float("inf"))],
)
def test_gamma_rejects_invalid_parameters(shape, scale):
    with pytest.raises(ValueError):
        Gamma(shape, scale)


def test_beta_pdf_cdf_and_moments():
    dist = Beta(2.0, 2.0)
    np.testing.assert_allclose(dist.pdf([0.25, 0.5, 0.75]), [1.125, 1.5, 1.125])
    np.testing.assert_allclose(dist.cdf([-1, 0, 0.5, 1, 2]),
                               [0, 0, 0.5, 1, 1], atol=1e-10)
    assert dist.mean == pytest.approx(0.5)
    assert dist.var == pytest.approx(1.0 / 20.0)


@pytest.mark.parametrize(
    "alpha, beta",
    [(0, 1), (-1, 1), (1, 0), (1, -1),
     (float("nan"), 1), (1, float("inf"))],
)
def test_beta_rejects_invalid_parameters(alpha, beta):
    with pytest.raises(ValueError):
        Beta(alpha, beta)


def test_beta_cdf_is_monotonic_and_bounded():
    values = Beta(2.5, 4.0).cdf(np.linspace(0, 1, 51))
    assert np.all(np.diff(values) >= -1e-12)
    assert np.all((values >= 0) & (values <= 1))

# Lognormal, Weibull, Chi-squared, and Student's t

def test_lognormal_pdf_cdf_and_moments():
    dist = Lognormal(mu=0.0, sigma=1.0)
    assert dist.pdf(1.0) == pytest.approx(1.0 / math.sqrt(2 * math.pi))
    np.testing.assert_allclose(dist.cdf([-1, 0, 1]), [0, 0, 0.5], atol=1e-12)
    assert dist.mean == pytest.approx(math.exp(0.5))
    assert dist.var == pytest.approx((math.e - 1) * math.e)


@pytest.mark.parametrize(
    "mu, sigma",
    [(0, 0), (0, -1), (float("nan"), 1), (0, float("inf"))],
)
def test_lognormal_rejects_invalid_parameters(mu, sigma):
    with pytest.raises(ValueError):
        Lognormal(mu, sigma)


def test_weibull_pdf_cdf_and_moments():
    dist = Weibull(shape=2.0, scale=3.0)
    assert dist.pdf(3.0) == pytest.approx(2 / (3 * math.e))
    assert dist.cdf(-1) == 0.0
    assert dist.cdf(3.0) == pytest.approx(1 - math.exp(-1))
    assert dist.mean == pytest.approx(3 * math.gamma(1.5))
    assert dist.var == pytest.approx(9 * (1 - math.pi / 4))


@pytest.mark.parametrize("shape, scale", [(0, 1), (-1, 1), (1, 0), (1, -1)])
def test_weibull_rejects_nonpositive_parameters(shape, scale):
    with pytest.raises(ValueError):
        Weibull(shape, scale)


def test_chi_squared_pdf_cdf_and_moments():
    dist = ChiSquared(df=4.0)
    assert dist.pdf(2.0) == pytest.approx(0.5 * math.exp(-1))
    assert dist.cdf(0.0) == 0.0
    assert dist.cdf(2.0) == pytest.approx(1 - 2 * math.exp(-1))
    assert dist.mean == 4.0
    assert dist.var == 8.0


@pytest.mark.parametrize("df", [0, -1, float("nan"), float("inf")])
def test_chi_squared_rejects_invalid_degrees_of_freedom(df):
    with pytest.raises(ValueError):
        ChiSquared(df)


def test_students_t_pdf_cdf_and_moments():
    dist = StudentsT(df=5.0)
    assert dist.pdf(0.0) == pytest.approx(
        math.gamma(3.0) / (math.sqrt(5 * math.pi) * math.gamma(2.5))
    )
    assert dist.cdf(0.0) == pytest.approx(0.5)
    assert dist.cdf(-1.0) == pytest.approx(1 - dist.cdf(1.0))
    assert dist.mean == 0.0
    assert dist.var == pytest.approx(5.0 / 3.0)


def test_students_t_undefined_moments_are_nan():
    assert math.isnan(StudentsT(1.0).mean)
    assert math.isnan(StudentsT(2.0).var)


@pytest.mark.parametrize("df", [0, -1, float("nan"), float("inf")])
def test_students_t_rejects_invalid_degrees_of_freedom(df):
    with pytest.raises(ValueError):
        StudentsT(df)

# Multivariate normal

def test_multivariate_normal_pdf_and_moments():
    dist = MultivariateNormal([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
    assert dist.pdf([0.0, 0.0])[0] == pytest.approx(1 / (2 * math.pi))
    np.testing.assert_allclose(dist.mean, [0, 0])
    np.testing.assert_allclose(dist.var, [1, 1])


def test_multivariate_normal_sample_shape_and_reproducibility():
    dist = MultivariateNormal([1.0, -1.0], [[2.0, 0.3], [0.3, 1.0]])
    a = dist.sample(25, rng=np.random.default_rng(10))
    b = dist.sample(25, rng=np.random.default_rng(10))
    assert a.shape == (25, 2)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "mean, cov",
    [
        ([0, 0], [[1, 0]]),
        ([[0, 0]], [[1, 0], [0, 1]]),
        ([0, 0], [[1, 2], [0, 1]]),
        ([0, 0], [[1, 0], [0, 0]]),
        ([float("nan"), 0], [[1, 0], [0, 1]]),
        ([0, 0], [[1, 0], [0, float("inf")]]),
    ],
)
def test_multivariate_normal_rejects_invalid_parameters(mean, cov):
    with pytest.raises(ValueError):
        MultivariateNormal(mean, cov)


def test_multivariate_normal_cdf_is_explicitly_unimplemented():
    dist = MultivariateNormal([0.0], [[1.0]])
    with pytest.raises(NotImplementedError):
        dist.cdf(0.0)

# Discrete distributions

def test_binomial_pmf_cdf_and_moments():
    dist = Binomial(n=4, p=0.5)
    np.testing.assert_allclose(dist.pmf([0, 1, 2, 3, 4, 5]),
                               [1/16, 4/16, 6/16, 4/16, 1/16, 0])
    np.testing.assert_allclose(dist.cdf([-1, 0, 2, 4, 5]),
                               [0, 1/16, 11/16, 1, 1])
    assert dist.mean == 2.0
    assert dist.var == 1.0


@pytest.mark.parametrize("p, expected", [(0.0, [1, 0, 0]), (1.0, [0, 0, 1])])
def test_binomial_pmf_probability_boundaries(p, expected):
    dist = Binomial(n=2, p=p)
    np.testing.assert_allclose(dist.pmf([0, 1, 2]), expected)


@pytest.mark.parametrize("n, p", [(0, 0.5), (-1, 0.5), (3, -0.1), (3, 1.1),
                                   (3, float("nan"))])
def test_binomial_rejects_invalid_parameters(n, p):
    with pytest.raises(ValueError):
        Binomial(n, p)


def test_binomial_pmf_is_zero_for_noninteger_and_out_of_support_values():
    dist = Binomial(5, 0.3)
    np.testing.assert_allclose(dist.pmf([-1, 1.5, 6]), [0, 0, 0])


def test_poisson_pmf_cdf_and_moments():
    dist = Poisson(lam=2.0)
    expected = [math.exp(-2), 2 * math.exp(-2), 2 * math.exp(-2)]
    np.testing.assert_allclose(dist.pmf([0, 1, 2]), expected)
    np.testing.assert_allclose(dist.cdf([-1, 0, 2]),
                               [0, math.exp(-2), 5 * math.exp(-2)])
    assert dist.mean == 2.0
    assert dist.var == 2.0


@pytest.mark.parametrize("lam", [-1, float("nan"), float("inf")])
def test_poisson_rejects_invalid_rate(lam):
    with pytest.raises(ValueError):
        Poisson(lam)


def test_poisson_pmf_is_zero_for_negative_and_noninteger_values():
    dist = Poisson(2.0)
    np.testing.assert_allclose(dist.pmf([-1, 1.5]), [0, 0])

# Empirical and Gaussian KDE distributions

def test_empirical_cdf_sampling_and_moments():
    dist = Empirical(np.array([3.0, 1.0, 2.0, 2.0]))
    np.testing.assert_allclose(dist.cdf([-1, 1, 2, 3, 4]),
                               [0, 0.25, 0.75, 1, 1])
    assert dist.mean == 2.0
    assert dist.var == pytest.approx(2.0 / 3.0)
    samples = dist.sample(100, rng=np.random.default_rng(4))
    assert set(np.unique(samples)).issubset({1.0, 2.0, 3.0})


@pytest.mark.parametrize("data", [[], [1.0], [1.0, float("nan")],
                                  [1.0, float("inf")]])
def test_empirical_rejects_too_few_or_nonfinite_data(data):
    with pytest.raises(ValueError):
        Empirical(np.asarray(data))


def test_kde_pdf_cdf_and_moments_with_fixed_bandwidth():
    dist = GaussianKDE(np.array([0.0, 2.0]), bandwidth=1.0)
    expected_pdf_at_zero = (
        1 / math.sqrt(2 * math.pi)
        + math.exp(-2) / math.sqrt(2 * math.pi)
    ) / 2
    assert dist.pdf(0.0) == pytest.approx(expected_pdf_at_zero)
    assert dist.cdf(1.0) == pytest.approx(0.5)
    assert dist.mean == 1.0
    assert dist.var == pytest.approx(3.0)


def test_kde_pdf_and_cdf_vector_shapes():
    dist = GaussianKDE(np.array([0.0, 1.0, 2.0]), bandwidth=0.5)
    assert np.isscalar(dist.pdf(1.0))
    assert np.isscalar(dist.cdf(1.0))
    assert dist.pdf(np.array([0.0, 1.0])).shape == (2,)
    assert dist.cdf(np.array([0.0, 1.0])).shape == (2,)


def test_kde_cdf_is_bounded_and_monotonic():
    dist = GaussianKDE(np.array([-1.0, 0.0, 1.0]), bandwidth=0.4)
    values = dist.cdf(np.linspace(-5, 5, 101))
    assert np.all(np.diff(values) >= -1e-12)
    assert np.all((values >= 0) & (values <= 1))


def test_kde_sample_shape_and_reproducibility():
    dist = GaussianKDE(np.array([0.0, 1.0, 2.0]), bandwidth=0.3)
    a = dist.sample(50, rng=np.random.default_rng(42))
    b = dist.sample(50, rng=np.random.default_rng(42))
    assert a.shape == (50,)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("bandwidth", [0, -1, float("nan"), float("inf")])
def test_kde_rejects_invalid_explicit_bandwidth(bandwidth):
    with pytest.raises(ValueError):
        GaussianKDE(np.array([0.0, 1.0]), bandwidth=bandwidth)


def test_kde_rejects_too_few_data_points():
    with pytest.raises(ValueError):
        GaussianKDE(np.array([1.0]))

# Numerical helper functions

@pytest.mark.parametrize(
    "a, x, expected",
    [
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 1 - math.exp(-1)),
        (2.0, 2.0, 1 - 3 * math.exp(-2)),
        (0.5, 1.0, math.erf(1.0)),
    ],
)
def test_regularized_gamma_p_known_values(a, x, expected):
    assert _regularized_gamma_p(a, x) == pytest.approx(expected, abs=1e-10)


def test_regularized_gamma_p_returns_zero_for_invalid_domain():
    assert _regularized_gamma_p(0.0, 1.0) == 0.0
    assert _regularized_gamma_p(1.0, -1.0) == 0.0


def test_regularized_gamma_q_continued_fraction_known_value():
    # Q(1, 2) = exp(-2)
    assert _regularized_gamma_q_cf(1.0, 2.0) == pytest.approx(math.exp(-2))


@pytest.mark.parametrize(
    "a, b, x, expected",
    [
        (1.0, 1.0, 0.25, 0.25),
        (2.0, 2.0, 0.5, 0.5),
        (2.0, 3.0, 0.5, 0.6875),
        (0.5, 0.5, 0.5, 0.5),
    ],
)
def test_incomplete_beta_known_values(a, b, x, expected):
    assert _incomplete_beta(a, b, x) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("x", [-0.1, 1.1])
def test_incomplete_beta_rejects_x_outside_unit_interval(x):
    with pytest.raises(ValueError):
        _incomplete_beta(2.0, 2.0, x)


def test_incomplete_beta_endpoint_values():
    assert _incomplete_beta(2.0, 3.0, 0.0) == 0.0
    assert _incomplete_beta(2.0, 3.0, 1.0) == 1.0


def test_erf_vectorized_helper_matches_math_erf():
    values = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    np.testing.assert_allclose(_erf_vec(values), [math.erf(v) for v in values])


def test_erf_vectorized_helper_supports_scalar_input():
    assert _erf_vec(0.5) == pytest.approx(math.erf(0.5))

def test_binomial_rejects_non_integer_n():
    with pytest.raises(TypeError):
        Binomial(3.5, 0.4)

    with pytest.raises(TypeError):
        Binomial(True, 0.4)


def test_poisson_accepts_zero_rate():
    distribution = Poisson(0)

    np.testing.assert_array_equal(
        distribution.pmf(np.array([0, 1, 2])),
        np.array([1.0, 0.0, 0.0]),
    )

    np.testing.assert_array_equal(
        distribution.cdf(np.array([-1, 0, 1])),
        np.array([0.0, 1.0, 1.0]),
    )


def test_poisson_rejects_negative_rate():
    with pytest.raises(ValueError):
        Poisson(-1)


def test_discrete_cdfs_handle_fractional_values():
    binomial = Binomial(5, 0.5)
    poisson = Poisson(2)

    assert binomial.cdf(2.7) == pytest.approx(binomial.cdf(2))
    assert poisson.cdf(2.7) == pytest.approx(poisson.cdf(2))


def test_gamma_cdf_at_positive_infinity():
    distribution = Gamma(2, 3)

    assert distribution.cdf(np.inf) == pytest.approx(1.0)


def test_chi_squared_cdf_at_positive_infinity():
    distribution = ChiSquared(4)

    assert distribution.cdf(np.inf) == pytest.approx(1.0)


def test_gamma_pdf_at_zero():
    assert np.isinf(Gamma(0.5, 1).pdf(0))
    assert Gamma(1, 2).pdf(0) == pytest.approx(0.5)
    assert Gamma(2, 1).pdf(0) == pytest.approx(0.0)


def test_chi_squared_pdf_at_zero():
    assert np.isinf(ChiSquared(1).pdf(0))
    assert ChiSquared(2).pdf(0) == pytest.approx(0.5)
    assert ChiSquared(4).pdf(0) == pytest.approx(0.0)


def test_beta_pdf_at_boundaries():
    assert np.isinf(Beta(0.5, 2).pdf(0))
    assert Beta(1, 2).pdf(0) == pytest.approx(2.0)
    assert Beta(2, 2).pdf(0) == pytest.approx(0.0)

    assert np.isinf(Beta(2, 0.5).pdf(1))
    assert Beta(2, 1).pdf(1) == pytest.approx(2.0)
    assert Beta(2, 2).pdf(1) == pytest.approx(0.0)


def test_weibull_pdf_at_zero():
    assert np.isinf(Weibull(0.5, 1).pdf(0))
    assert Weibull(1, 2).pdf(0) == pytest.approx(0.5)
    assert Weibull(2, 1).pdf(0) == pytest.approx(0.0)


def test_multivariate_normal_rejects_empty_mean():
    with pytest.raises(ValueError):
        MultivariateNormal([], [])


def test_empirical_rejects_non_finite_data():
    with pytest.raises(ValueError):
        Empirical([1.0, np.nan, 3.0])


def test_empirical_rejects_multidimensional_data():
    with pytest.raises(ValueError):
        Empirical([[1.0, 2.0], [3.0, 4.0]])


def test_empirical_cdf_scalar_output():
    distribution = Empirical([1.0, 2.0, 3.0])

    result = distribution.cdf(2.0)

    assert isinstance(result, float)
    assert result == pytest.approx(2 / 3)


def test_kde_rejects_non_finite_data():
    with pytest.raises(ValueError):
        GaussianKDE([1.0, np.nan, 3.0])


def test_kde_rejects_multidimensional_data():
    with pytest.raises(ValueError):
        GaussianKDE([[1.0, 2.0], [3.0, 4.0]])


def test_kde_rejects_constant_data_without_bandwidth():
    with pytest.raises(ValueError):
        GaussianKDE([2.0, 2.0, 2.0])


def test_kde_accepts_constant_data_with_bandwidth():
    distribution = GaussianKDE(
        [2.0, 2.0, 2.0],
        bandwidth=0.5,
    )

    assert distribution.bandwidth == pytest.approx(0.5)

@pytest.mark.parametrize(
    "distribution, method, values",
    [
        (Uniform(0, 1), "pdf", [0.2]),
        (Normal(), "pdf", [0.2]),
        (Exponential(), "pdf", [0.2]),
        (Gamma(2), "pdf", [0.2]),
        (Beta(2, 3), "pdf", [0.2]),
        (Lognormal(), "pdf", [0.2]),
        (Weibull(2), "pdf", [0.2]),
        (ChiSquared(3), "pdf", [0.2]),
        (StudentsT(5), "pdf", [0.2]),
        (Binomial(10, 0.5), "pmf", [2]),
        (Poisson(3), "pmf", [2]),
    ],
)

def test_distributions_evaluate_without_cpp(
    monkeypatch, distribution, method, values
):
    monkeypatch.setattr(backend, "CPP_AVAILABLE", False)
    monkeypatch.setattr(backend, "_cpp_core", None)

    result = getattr(distribution, method)(values)

    assert np.all(np.isfinite(result))


def test_exponential_cpp_sampling_uses_rate(monkeypatch):
    import montecarlo.simulation.distributions as distributions

    captured = {}

    def fake_native_sample(name, size, rng, *params):
        captured["name"] = name
        captured["params"] = params
        return np.array([1.0, 2.0])

    monkeypatch.setattr(distributions, "_native_sample", fake_native_sample)
    monkeypatch.setattr(
        distributions,
        "dispatch",
        lambda name, backend, python_call, cpp_call: cpp_call(),
    )

    dist = Exponential(scale=2.0, backend="cpp")
    result = dist.sample(2)

    assert captured["name"] == "exponential_samples"
    assert captured["params"] == (0.5,)
    np.testing.assert_array_equal(result, [1.0, 2.0])
