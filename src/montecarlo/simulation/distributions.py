"""Probability distributions for Monte Carlo simulation.

Provides continuous, discrete, multivariate and data-driven distributions,
with sampling and distribution-function evaluation. Selected operations can
use the optional native backend; unsupported operations remain Python-only.
"""

import math
from abc import ABC, abstractmethod
from numbers import Integral
from typing import Callable

import numpy as np

from montecarlo._backend import dispatch, validate_backend, cpp_function


# Internal numerical helpers

def _regularized_gamma_q_cf(a: float, x: float) -> float:
    if not math.isfinite(a) or a <= 0:
        return 1.0
    if math.isnan(x) or x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    if x < a + 1.0:
        return 1.0 - _regularized_gamma_p(a, x)

    tiny, epsilon = 1e-300, 1e-14
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d

    for i in range(1, 10001):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break

    log_factor = -x + a * math.log(x) - math.lgamma(a)
    return math.exp(log_factor) * h


def _regularized_gamma_p(a: float, x: float) -> float:
    if not math.isfinite(a) or a <= 0:
        return 0.0
    if math.isnan(x) or x < 0:
        return 0.0
    if x == 0:
        return 0.0
    if math.isinf(x):
        return 1.0
    if x >= a + 1.0:
        return 1.0 - _regularized_gamma_q_cf(a, x)

    ap = a
    term = total = 1.0 / a

    for _ in range(10000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-14:
            break

    log_factor = -x + a * math.log(x) - math.lgamma(a)
    return total * math.exp(log_factor)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    fpmin = 1e-30

    if abs(d) < fpmin:
        d = fpmin

    d = 1.0 / d
    h = d

    for m in range(1, 1001):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))

        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d

        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break

    return h


def _incomplete_beta(a: float, b: float, x: float) -> float:
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must be in [0, 1]")
    if x == 0.0 or x == 1.0:
        return x

    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)

    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a

    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _erf_vec(x):
    return np.vectorize(math.erf, otypes=[float])(x)


def _get_rng(rng):
    if rng is None:
        return np.random.default_rng()
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator or None")
    return rng


# Native backend helpers

def _seed_from_rng(rng):
    if rng is None:
        return int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    return int(rng.integers(0, np.iinfo(np.int64).max, dtype=np.int64))


def _sample_shape(size):
    """Validate size using NumPy's own shape validation."""
    if isinstance(size, bool):
        raise TypeError("size must be an integer or tuple of integers")
    if isinstance(size, Integral):
        if size < 0:
            raise ValueError("negative dimensions are not allowed")
        shape = (int(size),)
    elif isinstance(size, tuple):
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in size):
            raise TypeError("size tuple must contain integers")
        if any(v < 0 for v in size):
            raise ValueError("negative dimensions are not allowed")
        shape = tuple(int(v) for v in size)
    else:
        raise TypeError("size must be an integer or tuple of integers")

    count = math.prod(shape)
    if count > np.iinfo(np.int64).max:
        raise ValueError("requested sample size is too large")
    return shape, count


def _native_sample(name, size, rng, *params):
    shape, count = _sample_shape(size)
    if count == 0:
        return np.empty(shape, dtype=float)

    function = cpp_function(name)
    if function is None:
        raise NotImplementedError(f"C++ function '{name}' is unavailable")

    values = function(count, *params, _seed_from_rng(rng))
    return np.asarray(values, dtype=float).reshape(shape)


def _native_map(name, x, params, interior, python_edge, cast=float):
    """Use a scalar C++ function on supported values and Python at edges."""
    values = np.asarray(x, dtype=float)
    flat = values.reshape(-1)
    mask = np.asarray(interior(flat), dtype=bool)
    result = np.empty(flat.shape, dtype=float)

    if mask.any():
        function = cpp_function(name)
        if function is None:
            raise NotImplementedError(f"C++ function '{name}' is unavailable")
        result[mask] = np.fromiter(
            (function(cast(v), *params) for v in flat[mask]),
            dtype=float,
            count=int(mask.sum()),
        )

    if not mask.all():
        result[~mask] = np.asarray(python_edge(flat[~mask]), dtype=float)

    return result.reshape(values.shape)


class _BackendMixin:
    def _init_backend(self, backend):
        self.backend = validate_backend(backend)

    def _evaluate(self, name, x, params, interior, python_call, cast=float):
        values = np.asarray(x, dtype=float)

        return dispatch(
            name,
            backend=self.backend,
            python_call=lambda: python_call(values),
            cpp_call=lambda: _native_map(
                name, values, params, interior, python_call, cast
            ),
        )

    def _draw(self, name, size, rng, params, python_call):
        return dispatch(
            name,
            backend=self.backend,
            python_call=python_call,
            cpp_call=lambda: _native_sample(name, size, rng, *params),
        )

    def _python_only(self, operation, python_call):
        return dispatch(
            f"unsupported_{operation}",
            backend=self.backend,
            python_call=python_call,
            cpp_call=None,
        )


# Base distribution classes

class Distribution(ABC):
    """Abstract interface for probability distributions.
    
    Concrete distributions provide sampling, a cumulative distribution function,
    and analytical mean and variance where those quantities are defined."""
    @abstractmethod
    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        pass

    @abstractmethod
    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        pass

    @property
    @abstractmethod
    def mean(self):
        """Return the theoretical or empirical mean."""
        pass

    @property
    @abstractmethod
    def var(self):
        """Return the theoretical or empirical variance."""
        pass


class ContinuousDistribution(Distribution):
    """Base class for continuous probability distributions.
    
    Concrete subclasses implement a probability density function (PDF)."""
    @abstractmethod
    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        pass


class DiscreteDistribution(Distribution):
    """Base class for discrete probability distributions.
    
    Concrete subclasses implement a probability mass function (PMF)."""
    @abstractmethod
    def pmf(self, x):
        """Evaluate the probability mass function at the supplied values."""
        pass


# Continuous distributions

class Uniform(_BackendMixin, ContinuousDistribution):
    """Continuous uniform distribution on the interval [low, high]."""
    def __init__(self, low=0.0, high=1.0, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not (np.isfinite(low) and np.isfinite(high)):
            raise ValueError("Parameters must be finite")
        if low >= high:
            raise ValueError("low must be < high")
        self.low, self.high = float(low), float(high)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        
        return self._draw(
            "uniform_samples", size, rng, (self.low, self.high),
            lambda: _get_rng(rng).uniform(self.low, self.high, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        return self._evaluate(
            "uniform_pdf", x, (self.low, self.high),
            lambda v: np.isfinite(v) & (v > self.low) & (v < self.high),
            lambda v: np.where((v >= self.low) & (v <= self.high),
                               1.0 / (self.high - self.low), 0.0),
        )

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        return self._evaluate(
            "uniform_cdf", x, (self.low, self.high),
            lambda v: np.isfinite(v) & (v > self.low) & (v < self.high),
            lambda v: np.clip((v - self.low) / (self.high - self.low), 0, 1),
        )

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return (self.low + self.high) / 2

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return (self.high - self.low) ** 2 / 12


class Normal(_BackendMixin, ContinuousDistribution):
    """Normal (Gaussian) distribution parameterised by its mean and standard deviation."""
    def __init__(self, mu=0.0, sigma=1.0, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not (np.isfinite(mu) and np.isfinite(sigma)):
            raise ValueError("Parameters must be finite")
        if sigma <= 0:
            raise ValueError("sigma must be > 0")
        self.mu, self.sigma = float(mu), float(sigma)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._draw(
            "normal_samples", size, rng, (self.mu, self.sigma),
            lambda: _get_rng(rng).normal(self.mu, self.sigma, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            with np.errstate(over="ignore", invalid="ignore"):
                exponent = -0.5 * ((v - self.mu) / self.sigma) ** 2
                return np.exp(exponent) / (self.sigma * np.sqrt(2 * np.pi))
        return self._evaluate("normal_pdf", x, (self.mu, self.sigma),
                              np.isfinite, py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            z = (v - self.mu) / (self.sigma * np.sqrt(2))
            return 0.5 * (1.0 + _erf_vec(z))
        return self._evaluate("normal_cdf", x, (self.mu, self.sigma),
                              np.isfinite, py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.mu

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return self.sigma ** 2


class Exponential(_BackendMixin, ContinuousDistribution):
    """Exponential distribution parameterised by its positive scale (mean) parameter."""
    def __init__(self, scale=1.0, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not np.isfinite(scale):
            raise ValueError("scale must be finite")
        if scale <= 0:
            raise ValueError("scale must be > 0")
        self.scale = float(scale)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._draw(
            "exponential_samples", size, rng, (1.0 / self.scale,),
            lambda: _get_rng(rng).exponential(self.scale, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            return np.where(v >= 0, np.exp(-v / self.scale) / self.scale, 0.0)
        return self._evaluate("exponential_pdf", x, (1.0 / self.scale,),
                              lambda v: np.isfinite(v) & (v > 0), py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            return np.where(v >= 0, 1.0 - np.exp(-v / self.scale), 0.0)
        return self._evaluate("exponential_cdf", x, (1.0 / self.scale,),
                              lambda v: np.isfinite(v) & (v > 0), py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.scale

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return self.scale ** 2


class Gamma(_BackendMixin, ContinuousDistribution):
    """Gamma distribution parameterised by positive shape and scale parameters."""
    def __init__(self, shape, scale=1.0, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not (np.isfinite(shape) and np.isfinite(scale)):
            raise ValueError("Parameters must be finite")
        if shape <= 0 or scale <= 0:
            raise ValueError("shape and scale must be > 0")
        self.shape, self.scale = float(shape), float(scale)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._python_only(
            "gamma_sampling",
            lambda: _get_rng(rng).gamma(self.shape, self.scale, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = v ** (self.shape - 1) * np.exp(-v / self.scale)
                result /= math.gamma(self.shape) * self.scale ** self.shape
            boundary = np.inf if self.shape < 1 else (
                1.0 / self.scale if self.shape == 1 else 0.0
            )
            return np.where(v == 0, boundary, np.where(v >= 0, result, 0.0))
        return self._evaluate("gamma_pdf", x, (self.shape, self.scale),
                              lambda v: np.isfinite(v) & (v > 0), py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            return np.vectorize(
                lambda z: _regularized_gamma_p(self.shape, z / self.scale)
                if z > 0 else (np.nan if np.isnan(z) else 0.0),
                otypes=[float],
            )(v)
        return self._evaluate("gamma_cdf", x, (self.shape, self.scale),
                              lambda v: np.isfinite(v) & (v > 0), py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.shape * self.scale

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return self.shape * self.scale ** 2


class Beta(_BackendMixin, ContinuousDistribution):
    """Beta distribution supported on [0, 1], parameterised by positive alpha and beta values."""
    def __init__(self, alpha, beta, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not (np.isfinite(alpha) and np.isfinite(beta)):
            raise ValueError("Parameters must be finite")
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be > 0")
        self.alpha, self.beta = float(alpha), float(beta)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        
        return self._python_only(
            "beta_sampling",
            lambda: _get_rng(rng).beta(self.alpha, self.beta, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            beta_constant = (
                math.gamma(self.alpha) * math.gamma(self.beta)
                / math.gamma(self.alpha + self.beta)
            )
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = v ** (self.alpha - 1) * (1 - v) ** (self.beta - 1)
                result /= beta_constant
            lower = np.inf if self.alpha < 1 else (
                1.0 / beta_constant if self.alpha == 1 else 0.0
            )
            upper = np.inf if self.beta < 1 else (
                1.0 / beta_constant if self.beta == 1 else 0.0
            )
            result = np.where(v == 0, lower, result)
            result = np.where(v == 1, upper, result)
            return np.where((v >= 0) & (v <= 1), result, 0.0)

        return self._evaluate("beta_pdf", x, (self.alpha, self.beta),
                              lambda v: np.isfinite(v) & (v > 0) & (v < 1), py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            def one(z):
                if np.isnan(z):
                    return np.nan
                if z <= 0:
                    return 0.0
                if z >= 1:
                    return 1.0
                return _incomplete_beta(self.alpha, self.beta, z)
            return np.vectorize(one, otypes=[float])(v)
        return self._evaluate("beta_cdf", x, (self.alpha, self.beta),
                              lambda v: np.isfinite(v) & (v > 0) & (v < 1), py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        a, b = self.alpha, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1))


class Lognormal(_BackendMixin, ContinuousDistribution):
    """Lognormal distribution whose logarithm is normally distributed with parameters mu and sigma."""
    def __init__(self, mu=0.0, sigma=1.0, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not (np.isfinite(mu) and np.isfinite(sigma)):
            raise ValueError("Parameters must be finite")
        if sigma <= 0:
            raise ValueError("sigma must be > 0")
        self.mu, self.sigma = float(mu), float(sigma)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        
        return self._python_only(
            "lognormal_sampling",
            lambda: _get_rng(rng).lognormal(self.mu, self.sigma, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (np.log(v) - self.mu) / self.sigma
                result = np.exp(-0.5 * z ** 2) / (
                    v * self.sigma * np.sqrt(2 * np.pi)
                )
                return np.where(v > 0, result, 0.0)
        return self._evaluate("lognormal_pdf", x, (self.mu, self.sigma),
                              lambda v: np.isfinite(v) & (v > 0), py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (np.log(v) - self.mu) / (self.sigma * np.sqrt(2))
                return np.where(v > 0, 0.5 * (1 + _erf_vec(z)), 0.0)
        return self._evaluate("lognormal_cdf", x, (self.mu, self.sigma),
                              lambda v: np.isfinite(v) & (v > 0), py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return math.exp(self.mu + self.sigma ** 2 / 2)

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return (math.exp(self.sigma ** 2) - 1) * math.exp(
            2 * self.mu + self.sigma ** 2
        )


class Weibull(_BackendMixin, ContinuousDistribution):
    """Weibull distribution parameterised by positive shape and scale values."""
    def __init__(self, shape, scale=1.0, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not (np.isfinite(shape) and np.isfinite(scale)):
            raise ValueError("Parameters must be finite")
        if shape <= 0 or scale <= 0:
            raise ValueError("shape and scale must be > 0")
        self.shape, self.scale = float(shape), float(scale)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._python_only(
            "weibull_sampling",
            lambda: self.scale * _get_rng(rng).weibull(self.shape, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            k, s = self.shape, self.scale
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = (k / s) * (v / s) ** (k - 1) * np.exp(-(v / s) ** k)
            boundary = np.inf if k < 1 else (1.0 / s if k == 1 else 0.0)
            return np.where(v == 0, boundary, np.where(v >= 0, result, 0.0))
        return self._evaluate("weibull_pdf", x, (self.shape, self.scale),
                              lambda v: np.isfinite(v) & (v > 0), py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            with np.errstate(invalid="ignore", over="ignore"):
                return np.where(v >= 0, 1 - np.exp(-(v / self.scale) ** self.shape), 0.0)
        return self._evaluate("weibull_cdf", x, (self.shape, self.scale),
                              lambda v: np.isfinite(v) & (v > 0), py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.scale * math.gamma(1 + 1 / self.shape)

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return self.scale ** 2 * (
            math.gamma(1 + 2 / self.shape)
            - math.gamma(1 + 1 / self.shape) ** 2
        )


class ChiSquared(_BackendMixin, ContinuousDistribution):
    """Chi-squared distribution parameterised by its positive degrees of freedom."""
    def __init__(self, df, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not np.isfinite(df):
            raise ValueError("df must be finite")
        if df <= 0:
            raise ValueError("df must be > 0")
        self.df = float(df)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._python_only(
            "chi_squared_sampling",
            lambda: _get_rng(rng).chisquare(self.df, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = v ** (self.df / 2 - 1) * np.exp(-v / 2)
                result /= 2 ** (self.df / 2) * math.gamma(self.df / 2)
            boundary = np.inf if self.df < 2 else (0.5 if self.df == 2 else 0.0)
            return np.where(v == 0, boundary, np.where(v >= 0, result, 0.0))
        return self._evaluate("chi_squared_pdf", x, (self.df,),
                              lambda v: np.isfinite(v) & (v > 0), py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            return np.vectorize(
                lambda z: _regularized_gamma_p(self.df / 2, z / 2)
                if z > 0 else (np.nan if np.isnan(z) else 0.0),
                otypes=[float],
            )(v)
        return self._evaluate("chi_squared_cdf", x, (self.df,),
                              lambda v: np.isfinite(v) & (v > 0), py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.df

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return 2 * self.df


class StudentsT(_BackendMixin, ContinuousDistribution):
    """Student's t-distribution parameterised by its positive degrees of freedom."""
    def __init__(self, df, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not np.isfinite(df):
            raise ValueError("df must be finite")
        if df <= 0:
            raise ValueError("df must be > 0")
        self.df = float(df)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._python_only(
            "student_t_sampling",
            lambda: _get_rng(rng).standard_t(self.df, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def py(v):
            num = math.gamma((self.df + 1) / 2)
            den = np.sqrt(self.df * np.pi) * math.gamma(self.df / 2)
            return (num / den) * (1 + v ** 2 / self.df) ** (-(self.df + 1) / 2)
        return self._evaluate("student_t_pdf", x, (self.df,), np.isfinite, py)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def py(v):
            def one(value):
                if np.isnan(value):
                    return np.nan
                if value == 0:
                    return 0.5
                if math.isinf(value):
                    return 1.0 if value > 0 else 0.0
                xb = self.df / (self.df + value ** 2)
                ib = _incomplete_beta(self.df / 2, 0.5, xb)
                return 1 - 0.5 * ib if value > 0 else 0.5 * ib
            return np.vectorize(one, otypes=[float])(v)
        return self._evaluate("student_t_cdf", x, (self.df,), np.isfinite, py)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return 0.0 if self.df > 1 else float("nan")

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return self.df / (self.df - 2) if self.df > 2 else float("nan")


# Multivariate and data-driven distributions (Python implementation)

class MultivariateNormal(_BackendMixin, ContinuousDistribution):
    """Multivariate normal distribution with a vector mean and positive-definite covariance matrix.
    
    Sampling and density evaluation are provided; the CDF is not implemented."""
    def __init__(self, mean, cov, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        self._init_backend(backend)
        self.mean_vec = np.asarray(mean, dtype=float)
        self.cov_mat = np.asarray(cov, dtype=float)

        if self.mean_vec.size == 0:
            raise ValueError("mean must contain at least one dimension")
        if not (np.all(np.isfinite(self.mean_vec)) and np.all(np.isfinite(self.cov_mat))):
            raise ValueError("Mean and Covariance must contain finite values")
        if self.mean_vec.ndim != 1:
            raise ValueError("mean must be a 1D array")
        if self.cov_mat.shape != (len(self.mean_vec), len(self.mean_vec)):
            raise ValueError("cov must be a square matrix matching mean dimension")
        if not np.allclose(self.cov_mat, self.cov_mat.T):
            raise ValueError("cov must be symmetric")

        try:
            self._L = np.linalg.cholesky(self.cov_mat)
        except np.linalg.LinAlgError as exc:
            raise ValueError("cov must be positive definite") from exc

        _, self._log_det = np.linalg.slogdet(self.cov_mat)
        self._dim = len(self.mean_vec)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._python_only(
            "multivariate_normal_sampling",
            lambda: _get_rng(rng).multivariate_normal(self.mean_vec, self.cov_mat, size),
        )

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def calculate():
            values = np.atleast_2d(x)
            diff = values - self.mean_vec
            z = np.linalg.solve(self._L, diff.T)
            exponent = -0.5 * np.sum(z ** 2, axis=0)
            norm = -0.5 * (
                self._dim * np.log(2 * np.pi) + self._log_det
            )
            return np.exp(norm + exponent)
        return self._python_only("multivariate_normal_pdf", calculate)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        raise NotImplementedError("Multivariate CDF requires numerical integration.")

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.mean_vec

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return np.diag(self.cov_mat)


# Discrete distributions

class Binomial(_BackendMixin, DiscreteDistribution):
    """Binomial distribution counting successes in n independent Bernoulli trials."""
    def __init__(self, n, p, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if isinstance(n, bool) or not isinstance(n, Integral):
            raise TypeError("n must be an integer")
        if not np.isfinite(p):
            raise ValueError("p must be finite")
        if n < 1 or not (0 <= p <= 1):
            raise ValueError("Require n >= 1 and 0 <= p <= 1")
        self.n, self.p = int(n), float(p)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        if self.p in (0.0, 1.0):
            return self._python_only(
                "binomial_sampling",
                lambda: _get_rng(rng).binomial(self.n, self.p, size),
            )
        if self.n > np.iinfo(np.uint32).max:
            return self._python_only(
                "binomial_sampling",
                lambda: _get_rng(rng).binomial(self.n, self.p, size),
            )
        return self._draw(
            "binomial_samples", size, rng, (self.n, self.p),
            lambda: _get_rng(rng).binomial(self.n, self.p, size),
        )

    def pmf(self, x):
        """Evaluate the probability mass function at the supplied values."""
        values = np.asarray(x, dtype=float)
        valid = (
            np.isfinite(values) & (values >= 0) & (values <= self.n)
            & (values == np.floor(values))
        )
        
        def py(v):
            arr = np.asarray(v, dtype=float)
            flat = arr.reshape(-1)

            valid_flat = (
                np.isfinite(flat)
                & (flat >= 0)
                & (flat <= self.n)
                & (flat == np.floor(flat))
            )

            result = np.zeros(flat.shape, dtype=float)

            if self.p == 0:
                result[valid_flat & (flat == 0)] = 1.0

            elif self.p == 1:
                result[valid_flat & (flat == self.n)] = 1.0

            else:
                for index in np.flatnonzero(valid_flat):
                    k = int(flat[index])

                    logp = (
                        math.lgamma(self.n + 1)
                        - math.lgamma(k + 1)
                        - math.lgamma(self.n - k + 1)
                        + k * math.log(self.p)
                        + (self.n - k) * math.log1p(-self.p)
                    )

                    result[index] = math.exp(logp)

            return result.reshape(arr.shape)


        if self.p in (0.0, 1.0):
            return self._python_only("binomial_pmf", lambda: py(values))
        return self._evaluate(
            "binomial_pmf", values, (self.n, self.p),
            lambda v: (
                np.isfinite(v) & (v >= 0) & (v <= self.n)
                & (v == np.floor(v))
            ),
            py, int,
        )

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        values = np.asarray(x, dtype=float)

        def py(v):
            def one(value):
                if np.isnan(value):
                    return np.nan
                if value < 0:
                    return 0.0
                if value >= self.n:
                    return 1.0
                k = math.floor(value)
                if self.p == 0:
                    return 1.0
                if self.p == 1:
                    return 0.0
                return _incomplete_beta(self.n - k, k + 1, 1 - self.p)
            return np.vectorize(one, otypes=[float])(v)

        if self.p in (0.0, 1.0):
            return self._python_only("binomial_cdf", lambda: py(values))
        return self._evaluate(
            "binomial_cdf", values, (self.n, self.p),
            lambda v: np.isfinite(v) & (v >= 0) & (v < self.n),
            py, math.floor,
        )

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.n * self.p

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return self.n * self.p * (1 - self.p)


class Poisson(_BackendMixin, DiscreteDistribution):
    """Poisson distribution parameterised by its non-negative event-rate parameter lambda."""
    def __init__(self, lam, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("lam must be finite and non-negative")
        self.lam = float(lam)
        self._init_backend(backend)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        if self.lam == 0:
            return self._python_only(
                "poisson_sampling",
                lambda: _get_rng(rng).poisson(self.lam, size),
            )
        return self._draw(
            "poisson_samples", size, rng, (self.lam,),
            lambda: _get_rng(rng).poisson(self.lam, size),
        )

    def pmf(self, x):
        """Evaluate the probability mass function at the supplied values."""
        values = np.asarray(x, dtype=float)
        valid = np.isfinite(values) & (values >= 0) & (values == np.floor(values))

        def py(v):
            fallback_valid = (
                np.isfinite(v)
                & (v >= 0)
                & (v == np.floor(v))
            )
            if self.lam == 0:
                return np.where(fallback_valid & (v == 0), 1.0, 0.0)

            safe = np.where(fallback_valid, v, 0.0)
            lgamma = np.vectorize(math.lgamma, otypes=[float])
            logp = safe * math.log(self.lam) - self.lam - lgamma(safe + 1)
            return np.where(fallback_valid, np.exp(logp), 0.0)

        if self.lam == 0:
            return self._python_only("poisson_pmf", lambda: py(values))
        return self._evaluate(
            "poisson_pmf", values, (self.lam,),
            lambda v: (
                np.isfinite(v) & (v >= 0)
                & (v == np.floor(v))
                & (v <= np.iinfo(np.uint32).max)
            ),
            py, int,
        )

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        values = np.asarray(x, dtype=float)

        def py(v):
            def one(value):
                if np.isnan(value):
                    return np.nan
                if value < 0:
                    return 0.0
                if math.isinf(value):
                    return 1.0
                if self.lam == 0:
                    return 1.0
                k = math.floor(value)
                return 1.0 - _regularized_gamma_p(k + 1, self.lam)
            return np.vectorize(one, otypes=[float])(v)

        if self.lam == 0:
            return self._python_only("poisson_cdf", lambda: py(values))
        return self._evaluate(
            "poisson_cdf", values, (self.lam,),
            lambda v: (
                np.isfinite(v) & (v >= 0)
                & (np.floor(v) <= np.iinfo(np.uint32).max)
            ),
            py, math.floor,
        )

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return self.lam

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return self.lam


# Data-driven distributions (Python only)

class Empirical(_BackendMixin, Distribution):
    """Empirical distribution constructed from a finite collection of observed values."""
    """Strict empirical distribution (step-function CDF)."""

    def __init__(self, data, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        self._init_backend(backend)
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim != 1:
            raise ValueError("data must be a 1D array")
        if len(self.data) < 2:
            raise ValueError("Empirical distribution requires at least 2 data points")
        if not np.all(np.isfinite(self.data)):
            raise ValueError("Data must contain finite values")
        self.data = np.sort(self.data)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        return self._python_only(
            "empirical_sampling",
            lambda: _get_rng(rng).choice(self.data, size=size, replace=True),
        )

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def calculate():
            result = np.searchsorted(self.data, x, side="right") / len(self.data)
            return float(result) if np.ndim(result) == 0 else result
        return self._python_only("empirical_cdf", calculate)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return float(np.mean(self.data))

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return float(np.var(self.data, ddof=1))


class GaussianKDE(_BackendMixin, ContinuousDistribution):
    """Gaussian kernel density estimate fitted to one-dimensional observations."""
    """Kernel Density Estimation using a Gaussian kernel."""

    def __init__(self, data, bandwidth=None, *, backend="auto"):
        """Initialise the distribution and validate its parameters."""
        self._init_backend(backend)
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim != 1:
            raise ValueError("data must be a 1D array")
        if len(self.data) < 2:
            raise ValueError("KDE requires at least 2 data points")
        if not np.all(np.isfinite(self.data)):
            raise ValueError("Data must contain finite values")
        self.data = np.sort(self.data)

        if bandwidth is None:
            std = np.std(self.data, ddof=1)
            if std == 0:
                raise ValueError("Cannot calculate automatic bandwidth for constant data")
            self.bandwidth = 1.06 * std * len(self.data) ** (-1 / 5)
        else:
            if not np.isfinite(bandwidth) or bandwidth <= 0:
                raise ValueError("bandwidth must be finite and > 0")
            self.bandwidth = float(bandwidth)

    def sample(self, size, rng=None) -> np.ndarray:
        """Draw random samples.
        
        Args:
            size (int | tuple[int, ...]): Output sample shape.
            rng (numpy.random.Generator | None): Generator for reproducible sampling.
        
        Returns:
            numpy.ndarray: Generated samples."""
        def calculate():
            generator = _get_rng(rng)
            base = generator.choice(self.data, size=size, replace=True)
            return base + generator.normal(0, self.bandwidth, size)
        return self._python_only("kde_sampling", calculate)

    def pdf(self, x):
        """Evaluate the probability density function at the supplied values."""
        def calculate():
            values = np.atleast_1d(x)
            diff = (values[:, None] - self.data[None, :]) / self.bandwidth
            kernels = np.exp(-0.5 * diff ** 2) / (
                self.bandwidth * np.sqrt(2 * np.pi)
            )
            result = np.mean(kernels, axis=1)
            return result if len(result) > 1 else result[0]
        return self._python_only("kde_pdf", calculate)

    def cdf(self, x):
        """Evaluate the cumulative distribution function at the supplied values."""
        def calculate():
            values = np.atleast_1d(x)
            z = (values[:, None] - self.data[None, :]) / self.bandwidth
            result = np.mean(0.5 * (1 + _erf_vec(z / np.sqrt(2))), axis=1)
            return result if len(result) > 1 else result[0]
        return self._python_only("kde_cdf", calculate)

    @property
    def mean(self):
        """Return the theoretical or empirical mean."""
        return float(np.mean(self.data))

    @property
    def var(self):
        """Return the theoretical or empirical variance."""
        return float(np.var(self.data, ddof=1) + self.bandwidth ** 2)
