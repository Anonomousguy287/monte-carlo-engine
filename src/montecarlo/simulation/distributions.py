"""Continuous and discrete probability distributions."""

import math
from abc import ABC, abstractmethod
from typing import Callable
from numbers import Integral

import numpy as np


# Internal Numerical Math Helpers 

def _regularized_gamma_q_cf(a: float, x: float) -> float:
    """Evaluate the regularized upper incomplete gamma function Q(a, x)
    using a continued fraction.
    """
    if not math.isfinite(a) or a <= 0:
        return 1.0

    if math.isnan(x) or x <= 0:
        return 1.0

    if math.isinf(x):
        return 0.0

    if x < a + 1.0:
        return 1.0 - _regularized_gamma_p(a, x)

    max_iterations = 10000
    epsilon = 1e-14
    tiny = 1e-300

    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d

    for i in range(1, max_iterations + 1):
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
    """Evaluate the regularized lower incomplete gamma function P(a, x)."""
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

    max_iterations = 10000
    epsilon = 1e-14

    ap = a
    term = 1.0 / a
    total = term

    for _ in range(max_iterations):
        ap += 1.0
        term *= x / ap
        total += term

        if abs(term) < abs(total) * epsilon:
            break

    log_factor = -x + a * math.log(x) - math.lgamma(a)
    return total * math.exp(log_factor)

def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction used by the incomplete beta function."""
    max_iterations = 1000
    epsilon = 1e-12
    fpmin = 1e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap

    if abs(d) < fpmin:
        d = fpmin

    d = 1.0 / d
    h = d

    for m in range(1, max_iterations + 1):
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

        aa = -(a + m) * (qab + m) * x / (
            (a + m2) * (qap + m2)
        )
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d

        delta = d * c
        h *= delta

        if abs(delta - 1.0) < epsilon:
            break

    return h


def _incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")

    if not 0.0 <= x <= 1.0:
        raise ValueError("x must be in [0, 1]")

    if x == 0.0 or x == 1.0:
        return x

    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )

    front = math.exp(log_front)

    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a

    return 1.0 - (
        front * _beta_continued_fraction(b, a, 1.0 - x) / b
    )


def _erf_vec(x: np.ndarray | float) -> np.ndarray:
    """Vectorized math.erf for NumPy arrays."""
    return np.vectorize(math.erf)(x)


def _get_rng(rng: np.random.Generator | None) -> np.random.Generator:
    return np.random.default_rng() if rng is None else rng


# Base Distribution Classes

class Distribution(ABC):
    """Base class for all distributions."""
    
    @abstractmethod
    def sample(
        self, 
        size: int | tuple[int, ...], 
        rng: np.random.Generator | None = None
    ) -> np.ndarray:
        pass

    @abstractmethod
    def cdf(self, x: np.ndarray | float) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def mean(self) -> float | np.ndarray:
        pass

    @property
    @abstractmethod
    def var(self) -> float | np.ndarray:
        pass


class ContinuousDistribution(Distribution):
    """Base class for continuous distributions requiring a PDF."""
    
    @abstractmethod
    def pdf(self, x: np.ndarray | float) -> np.ndarray:
        pass


class DiscreteDistribution(Distribution):
    """Base class for discrete distributions requiring a PMF."""
    
    @abstractmethod
    def pmf(self, x: np.ndarray | float) -> np.ndarray:
        pass


# Continuous Distributions

class Uniform(ContinuousDistribution):
    def __init__(self, low: float = 0.0, high: float = 1.0):
        if not (np.isfinite(low) and np.isfinite(high)):
            raise ValueError("Parameters must be finite")
        if low >= high:
            raise ValueError("low must be < high")
        self.low = low
        self.high = high

    def sample(self, size, rng=None):
        return _get_rng(rng).uniform(self.low, self.high, size)

    def pdf(self, x):
        x = np.asarray(x)
        return np.where(
            (x >= self.low) & (x <= self.high),
            1.0 / (self.high - self.low),
            0.0
        )

    def cdf(self, x):
        x = np.asarray(x)
        return np.clip((x - self.low) / (self.high - self.low), 0.0, 1.0)

    @property
    def mean(self) -> float:
        return (self.low + self.high) / 2

    @property
    def var(self) -> float:
        return (self.high - self.low) ** 2 / 12


class Normal(ContinuousDistribution):
    def __init__(self, mu: float = 0.0, sigma: float = 1.0):
        if not (np.isfinite(mu) and np.isfinite(sigma)):
            raise ValueError("Parameters must be finite")
        if sigma <= 0:
            raise ValueError("sigma must be > 0")
        self.mu = mu
        self.sigma = sigma

    def sample(self, size, rng=None):
        return _get_rng(rng).normal(self.mu, self.sigma, size)

    def pdf(self, x):
        x = np.asarray(x)
        exponent = -0.5 * ((x - self.mu) / self.sigma) ** 2
        return np.exp(exponent) / (self.sigma * np.sqrt(2 * np.pi))

    def cdf(self, x):
        x = np.asarray(x)
        z = (x - self.mu) / (self.sigma * np.sqrt(2))
        return 0.5 * (1.0 + _erf_vec(z))

    @property
    def mean(self) -> float:
        return self.mu

    @property
    def var(self) -> float:
        return self.sigma ** 2


class Exponential(ContinuousDistribution):
    def __init__(self, scale: float = 1.0):
        if not np.isfinite(scale):
            raise ValueError("scale must be finite")
        if scale <= 0:
            raise ValueError("scale must be > 0")
        self.scale = scale

    def sample(self, size, rng=None):
        return _get_rng(rng).exponential(self.scale, size)

    def pdf(self, x):
        x = np.asarray(x)
        return np.where(x >= 0, np.exp(-x / self.scale) / self.scale, 0.0)

    def cdf(self, x):
        x = np.asarray(x)
        return np.where(x >= 0, 1.0 - np.exp(-x / self.scale), 0.0)

    @property
    def mean(self) -> float:
        return self.scale

    @property
    def var(self) -> float:
        return self.scale ** 2


class Gamma(ContinuousDistribution):
    def __init__(self, shape: float, scale: float = 1.0):
        if not (np.isfinite(shape) and np.isfinite(scale)):
            raise ValueError("Parameters must be finite")
        if shape <= 0 or scale <= 0:
            raise ValueError("shape and scale must be > 0")
        self.shape = shape
        self.scale = scale

    def sample(self, size, rng=None):
        return _get_rng(rng).gamma(self.shape, self.scale, size)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            numerator = x ** (self.shape - 1) * np.exp(-x / self.scale)
            denominator = (
                math.gamma(self.shape) * self.scale ** self.shape
            )
            result = numerator / denominator

        if self.shape < 1:
            boundary_value = np.inf
        elif self.shape == 1:
            boundary_value = 1.0 / self.scale
        else:
            boundary_value = 0.0

        result = np.where(x == 0, boundary_value, result)

        return np.where(x >= 0, result, 0.0)

    def cdf(self, x):
        x = np.asarray(x)
        func = lambda v: _regularized_gamma_p(self.shape, v / self.scale) if v > 0 else 0.0
        return np.vectorize(func, otypes=[float])(x)

    @property
    def mean(self) -> float:
        return self.shape * self.scale

    @property
    def var(self) -> float:
        return self.shape * self.scale ** 2


class Beta(ContinuousDistribution):
    def __init__(self, alpha: float, beta: float):
        if not (np.isfinite(alpha) and np.isfinite(beta)):
            raise ValueError("Parameters must be finite")
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be > 0")
        self.alpha = alpha
        self.beta = beta

    def sample(self, size, rng=None):
        return _get_rng(rng).beta(self.alpha, self.beta, size)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)

        beta_constant = (
            math.gamma(self.alpha)
            * math.gamma(self.beta)
            / math.gamma(self.alpha + self.beta)
        )

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            numerator = (
                x ** (self.alpha - 1)
                * (1 - x) ** (self.beta - 1)
            )
            result = numerator / beta_constant

        if self.alpha < 1:
            lower_boundary = np.inf
        elif self.alpha == 1:
            lower_boundary = 1.0 / beta_constant
        else:
            lower_boundary = 0.0

        if self.beta < 1:
            upper_boundary = np.inf
        elif self.beta == 1:
            upper_boundary = 1.0 / beta_constant
        else:
            upper_boundary = 0.0

        result = np.where(x == 0, lower_boundary, result)
        result = np.where(x == 1, upper_boundary, result)

        return np.where((x >= 0) & (x <= 1), result, 0.0)

    def cdf(self, x):
        x = np.asarray(x)
        func = lambda v: _incomplete_beta(self.alpha, self.beta, v) if 0 < v < 1 else (0.0 if v <= 0 else 1.0)
        return np.vectorize(func)(x)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))


class Lognormal(ContinuousDistribution):
    def __init__(self, mu: float = 0.0, sigma: float = 1.0):
        if not (np.isfinite(mu) and np.isfinite(sigma)):
            raise ValueError("Parameters must be finite")
        if sigma <= 0:
            raise ValueError("sigma must be > 0")
        self.mu = mu
        self.sigma = sigma

    def sample(self, size, rng=None):
        return _get_rng(rng).lognormal(self.mu, self.sigma, size)

    def pdf(self, x):
        x = np.asarray(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            exponent = -0.5 * ((np.log(x) - self.mu) / self.sigma) ** 2
            num = np.exp(exponent)
            den = x * self.sigma * np.sqrt(2 * np.pi)
            return np.where(x > 0, num / den, 0.0)

    def cdf(self, x):
        x = np.asarray(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(x) - self.mu) / (self.sigma * np.sqrt(2))
            return np.where(x > 0, 0.5 * (1.0 + _erf_vec(z)), 0.0)

    @property
    def mean(self) -> float:
        return math.exp(self.mu + self.sigma ** 2 / 2)

    @property
    def var(self) -> float:
        return (math.exp(self.sigma ** 2) - 1) * math.exp(2 * self.mu + self.sigma ** 2)


class Weibull(ContinuousDistribution):
    def __init__(self, shape: float, scale: float = 1.0):
        if not (np.isfinite(shape) and np.isfinite(scale)):
            raise ValueError("Parameters must be finite")
        if shape <= 0 or scale <= 0:
            raise ValueError("shape and scale must be > 0")
        self.shape = shape
        self.scale = scale

    def sample(self, size, rng=None):
        return self.scale * _get_rng(rng).weibull(self.shape, size)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)

        k = self.shape
        scale = self.scale

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = (
                (k / scale)
                * (x / scale) ** (k - 1)
                * np.exp(-(x / scale) ** k)
            )

        if k < 1:
            boundary_value = np.inf
        elif k == 1:
            boundary_value = 1.0 / scale
        else:
            boundary_value = 0.0

        result = np.where(x == 0, boundary_value, result)
        return np.where(x >= 0, result, 0.0)

    def cdf(self, x):
        x = np.asarray(x)
        return np.where(x >= 0, 1.0 - np.exp(-(x / self.scale) ** self.shape), 0.0)

    @property
    def mean(self) -> float:
        return self.scale * math.gamma(1 + 1 / self.shape)

    @property
    def var(self) -> float:
        term1 = math.gamma(1 + 2 / self.shape)
        term2 = math.gamma(1 + 1 / self.shape) ** 2
        return self.scale ** 2 * (term1 - term2)


class ChiSquared(ContinuousDistribution):
    def __init__(self, df: float):
        if not np.isfinite(df):
            raise ValueError("df must be finite")
        if df <= 0:
            raise ValueError("df must be > 0")
        self.df = df

    def sample(self, size, rng=None):
        return _get_rng(rng).chisquare(self.df, size)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            numerator = x ** (self.df / 2 - 1) * np.exp(-x / 2)
            denominator = 2 ** (self.df / 2) * math.gamma(self.df / 2)
            result = numerator / denominator

        if self.df < 2:
            boundary_value = np.inf
        elif self.df == 2:
            boundary_value = 0.5
        else:
            boundary_value = 0.0

        result = np.where(x == 0, boundary_value, result)

        return np.where(x >= 0, result, 0.0)

    def cdf(self, x):
        x = np.asarray(x)
        func = lambda v: _regularized_gamma_p(self.df / 2, v / 2) if v > 0 else 0.0
        return np.vectorize(func, otypes=[float])(x)

    @property
    def mean(self) -> float:
        return self.df

    @property
    def var(self) -> float:
        return 2 * self.df


class StudentsT(ContinuousDistribution):
    def __init__(self, df: float):
        if not np.isfinite(df):
            raise ValueError("df must be finite")
        if df <= 0:
            raise ValueError("df must be > 0")
        self.df = df

    def sample(self, size, rng=None):
        return _get_rng(rng).standard_t(self.df, size)

    def pdf(self, x):
        x = np.asarray(x)
        num = math.gamma((self.df + 1) / 2)
        den = np.sqrt(self.df * np.pi) * math.gamma(self.df / 2)
        return (num / den) * (1 + x ** 2 / self.df) ** (-(self.df + 1) / 2)

    def cdf(self, x):
        x = np.asarray(x)
        
        def _t_cdf(val: float) -> float:
            if val == 0:
                return 0.5
            x_beta = self.df / (self.df + val ** 2)
            i_beta = _incomplete_beta(self.df / 2, 0.5, x_beta)
            return 1.0 - 0.5 * i_beta if val > 0 else 0.5 * i_beta
            
        return np.vectorize(_t_cdf)(x)

    @property
    def mean(self) -> float:
        return 0.0 if self.df > 1 else float("nan")

    @property
    def var(self) -> float:
        return self.df / (self.df - 2) if self.df > 2 else float("nan")


class MultivariateNormal(ContinuousDistribution):
    def __init__(self, mean: np.ndarray | list[float], cov: np.ndarray | list[list[float]]):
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
            # Cholesky decomposition enforces positive-definiteness
            self._L = np.linalg.cholesky(self.cov_mat)
        except np.linalg.LinAlgError as exc:
            raise ValueError("cov must be positive definite") from exc
            
        _, self._log_det = np.linalg.slogdet(self.cov_mat)
        self._dim = len(self.mean_vec)

    def sample(self, size, rng=None):
        return _get_rng(rng).multivariate_normal(self.mean_vec, self.cov_mat, size)

    def pdf(self, x):
        x = np.atleast_2d(x)
        diff = x - self.mean_vec
        
        # Solve L z = diff.T using the precomputed Cholesky factor (more stable than inverse)
        z = np.linalg.solve(self._L, diff.T)
        exponent = -0.5 * np.sum(z**2, axis=0)
        
        # log(norm_const) = -0.5 * (dim * log(2pi) + log_det)
        log_norm_const = -0.5 * (self._dim * np.log(2 * np.pi) + self._log_det)
        
        return np.exp(log_norm_const + exponent)

    def cdf(self, x):
        raise NotImplementedError("Multivariate CDF requires numerical integration.")

    @property
    def mean(self) -> np.ndarray:
        return self.mean_vec

    @property
    def var(self) -> np.ndarray:
        return np.diag(self.cov_mat)


# Discrete Distributions

class Binomial(DiscreteDistribution):
    def __init__(self, n: int, p: float):
        if isinstance(n, bool) or not isinstance(n, Integral):
            raise TypeError("n must be an integer")

        if not np.isfinite(p):
            raise ValueError("p must be finite")

        if n < 1 or not (0 <= p <= 1):
            raise ValueError("Require n >= 1 and 0 <= p <= 1")

        self.n = int(n)
        self.p = float(p)

    def sample(self, size, rng=None):
        return _get_rng(rng).binomial(self.n, self.p, size)

    def pmf(self, x):
        x = np.asarray(x, dtype=float)

        valid = (
            np.isfinite(x)
            & (x >= 0)
            & (x <= self.n)
            & (x == np.floor(x))
        )

        safe_x = np.where(valid, x, 0.0)

        lgamma = np.vectorize(math.lgamma, otypes=[float])

        log_pmf = (
            math.lgamma(self.n + 1)
            - lgamma(safe_x + 1)
            - lgamma(self.n - safe_x + 1)
            + safe_x * np.log(self.p) if self.p > 0 else np.zeros_like(x)
        )

        if self.p == 0:
            result = np.where(safe_x == 0, 1.0, 0.0)
        elif self.p == 1:
            result = np.where(safe_x == self.n, 1.0, 0.0)
        else:
            log_pmf += (self.n - safe_x) * np.log1p(-self.p)
            result = np.exp(log_pmf)

        return np.where(valid, result, 0.0)

    def cdf(self, x):
        x = np.asarray(x, dtype=float)

        def _binom_cdf(value):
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

            return _incomplete_beta(
                self.n - k,
                k + 1,
                1.0 - self.p,
            )

        return np.vectorize(_binom_cdf, otypes=[float])(x)

    @property
    def mean(self) -> float:
        return self.n * self.p

    @property
    def var(self) -> float:
        return self.n * self.p * (1 - self.p)


class Poisson(DiscreteDistribution):
    def __init__(self, lam: float):
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("lam must be finite and positive")

        self.lam = float(lam)

    def sample(self, size, rng=None):
        return _get_rng(rng).poisson(self.lam, size)

    def pmf(self, x):
        x = np.asarray(x, dtype=float)

        valid = (
            np.isfinite(x)
            & (x >= 0)
            & (x == np.floor(x))
        )

        if self.lam == 0:
            return np.where(valid & (x == 0), 1.0, 0.0)

        safe_x = np.where(valid, x, 0.0)

        lgamma = np.vectorize(math.lgamma, otypes=[float])

        log_pmf = (
            safe_x * math.log(self.lam)
            - self.lam
            - lgamma(safe_x + 1)
        )

        return np.where(valid, np.exp(log_pmf), 0.0)

    def cdf(self, x):
        x = np.asarray(x, dtype=float)

        def _pois_cdf(value):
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

        return np.vectorize(_pois_cdf, otypes=[float])(x)

    @property
    def mean(self) -> float:
        return self.lam

    @property
    def var(self) -> float:
        return self.lam


# Data-driven Distributions

class Empirical(Distribution):
    """Strict empirical distribution (step-function CDF)."""
    
    def __init__(self, data: np.ndarray):
        self.data = np.asarray(data, dtype=float)

        if self.data.ndim != 1:
            raise ValueError("data must be a 1D array")

        if len(self.data) < 2:
            raise ValueError(
                "Empirical distribution requires at least 2 data points"
            )

        if not np.all(np.isfinite(self.data)):
            raise ValueError("Data must contain finite values")

        self.data = np.sort(self.data)

    def sample(self, size, rng=None):
        return _get_rng(rng).choice(self.data, size=size, replace=True)

    def cdf(self, x):
        result = (
            np.searchsorted(self.data, x, side="right")
            / len(self.data)
        )

        return float(result) if np.ndim(result) == 0 else result

    @property
    def mean(self) -> float:
        return float(np.mean(self.data))

    @property
    def var(self) -> float:
        return float(np.var(self.data, ddof=1))


class GaussianKDE(ContinuousDistribution):
    """Kernel Density Estimation using a Gaussian kernel."""
    
    def __init__(self, data: np.ndarray, bandwidth: float | None = None):
        self.data = np.asarray(data, dtype=float)

        if self.data.ndim != 1:
            raise ValueError("data must be a 1D array")

        if len(self.data) < 2:
            raise ValueError("KDE requires at least 2 data points")

        if not np.all(np.isfinite(self.data)):
            raise ValueError("Data must contain finite values")

        self.data = np.sort(self.data)

        if bandwidth is None:
            standard_deviation = np.std(self.data, ddof=1)

            if standard_deviation == 0:
                raise ValueError(
                    "Cannot calculate automatic bandwidth "
                    "for constant data"
                )

            self.bandwidth = (
                1.06
                * standard_deviation
                * len(self.data) ** (-1 / 5)
            )

        else:
            if not np.isfinite(bandwidth) or bandwidth <= 0:
                raise ValueError("bandwidth must be finite and > 0")

            self.bandwidth = float(bandwidth)

    def sample(self, size, rng=None):
        rng = _get_rng(rng)
        # Sample from data, then add Gaussian noise (smoothed bootstrap)
        base_samples = rng.choice(self.data, size=size, replace=True)
        return base_samples + rng.normal(0, self.bandwidth, size)

    def pdf(self, x):
        x_arr = np.atleast_1d(x)
        
        # Broadcasting: (M, 1) - (1, N) -> (M, N)
        diff = (x_arr[:, None] - self.data[None, :]) / self.bandwidth
        kernels = np.exp(-0.5 * diff ** 2) / (self.bandwidth * np.sqrt(2 * np.pi))
        
        result = np.mean(kernels, axis=1)
        return result if len(result) > 1 else result[0]

    def cdf(self, x):
        x_arr = np.atleast_1d(x)
        
        # CDF of Gaussian KDE is the mean of the error functions
        z = (x_arr[:, None] - self.data[None, :]) / self.bandwidth
        cdfs = 0.5 * (1.0 + _erf_vec(z / np.sqrt(2)))
        
        result = np.mean(cdfs, axis=1)
        return result if len(result) > 1 else result[0]

    @property
    def mean(self) -> float:
        return float(np.mean(self.data))

    @property
    def var(self) -> float:
        # Variance of KDE is var(data) + bandwidth^2
        return float(np.var(self.data, ddof=1) + self.bandwidth ** 2)