"""Continuous and discrete probability distributions."""

import math
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


# ==========================================
# Internal Numerical Math Helpers (No SciPy)
# ==========================================

def _regularized_gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma function P(a, x) via series expansion."""
    if x < 0 or a <= 0:
        return 0.0
    if x == 0:
        return 0.0
    if x > a + 1:
        # Use the continued fraction for the upper incomplete gamma
        # to prevent catastrophic cancellation for large x
        return 1.0 - _regularized_gamma_q_cf(a, x)
    
    term = 1.0 / a
    total = term
    for n in range(1, 1000):
        term *= x / (a + n)
        total += term
        if abs(term) < abs(total) * 1e-12:
            break
            
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _regularized_gamma_q_cf(a: float, x: float) -> float:
    """Continued fraction for the upper incomplete gamma Q(a, x)."""
    fpmin = 1e-30
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
            
    return h * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via continued fraction."""
    if x < 0 or x > 1:
        raise ValueError("x must be in [0, 1]")
    if x == 0 or x == 1:
        return x
    
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    
    # Continued fraction (Lentz's algorithm)
    f, c, d = 1.0, 1.0, 0.0
    for m in range(1, 1000):
        numerator = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + numerator * d
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        c = 1.0 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        f *= c * d
        
        numerator = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numerator * d
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        c = 1.0 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < 1e-12:
            break
            
    return front * f


def _erf_vec(x: np.ndarray | float) -> np.ndarray:
    """Vectorized math.erf for NumPy arrays."""
    return np.vectorize(math.erf)(x)


def _get_rng(rng: np.random.Generator | None) -> np.random.Generator:
    """Helper to ensure consistent RNG handling."""
    return np.random.default_rng() if rng is None else rng


# ==========================================
# Base Distribution
# ==========================================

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
    def pdf(self, x: np.ndarray | float) -> np.ndarray:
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


# ==========================================
# Continuous Distributions
# ==========================================

class Uniform(Distribution):
    def __init__(self, low: float = 0.0, high: float = 1.0):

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


class Normal(Distribution):
    def __init__(self, mu: float = 0.0, sigma: float = 1.0):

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


class Exponential(Distribution):
    def __init__(self, scale: float = 1.0):

        if scale <= 0:
            raise ValueError("scale must be > 0")
        self.scale = scale

    def sample(self, size, rng=None):

        return _get_rng(rng).exponential(self.scale, size)

    def pdf(self, x):

        x = np.asarray(x)
        return np.where(
            x >= 0,
            np.exp(-x / self.scale) / self.scale,
            0.0
        )

    def cdf(self, x):

        x = np.asarray(x)
        return np.where(
            x >= 0,
            1.0 - np.exp(-x / self.scale),
            0.0
        )

    @property
    def mean(self) -> float:

        return self.scale

    @property
    def var(self) -> float:

        return self.scale ** 2


class Gamma(Distribution):
    def __init__(self, shape: float, scale: float = 1.0):

        if shape <= 0 or scale <= 0:
            raise ValueError("shape and scale must be > 0")
        self.shape = shape
        self.scale = scale

    def sample(self, size, rng=None):

        return _get_rng(rng).gamma(self.shape, self.scale, size)

    def pdf(self, x):

        x = np.asarray(x)
        num = x ** (self.shape - 1) * np.exp(-x / self.scale)
        den = math.gamma(self.shape) * self.scale ** self.shape
        return np.where(x > 0, num / den, 0.0)

    def cdf(self, x):

        x = np.asarray(x)
        func = lambda v: _regularized_gamma_p(self.shape, v / self.scale) if v > 0 else 0.0
        return np.vectorize(func)(x)

    @property
    def mean(self) -> float:

        return self.shape * self.scale

    @property
    def var(self) -> float:

        return self.shape * self.scale ** 2


class Beta(Distribution):
    def __init__(self, alpha: float, beta: float):

        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be > 0")
        self.alpha = alpha
        self.beta = beta

    def sample(self, size, rng=None):

        return _get_rng(rng).beta(self.alpha, self.beta, size)

    def pdf(self, x):

        x = np.asarray(x)
        b_const = math.gamma(self.alpha) * math.gamma(self.beta) / math.gamma(self.alpha + self.beta)
        num = x ** (self.alpha - 1) * (1 - x) ** (self.beta - 1)
        return np.where(
            (x >= 0) & (x <= 1),
            num / b_const,
            0.0
        )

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


class Lognormal(Distribution):
    def __init__(self, mu: float = 0.0, sigma: float = 1.0):

        if sigma <= 0:
            raise ValueError("sigma must be > 0")
        self.mu = mu
        self.sigma = sigma

    def sample(self, size, rng=None):

        return _get_rng(rng).lognormal(self.mu, self.sigma, size)

    def pdf(self, x):

        x = np.asarray(x)
        exponent = -0.5 * ((np.log(x) - self.mu) / self.sigma) ** 2
        num = np.exp(exponent)
        den = x * self.sigma * np.sqrt(2 * np.pi)
        return np.where(x > 0, num / den, 0.0)

    def cdf(self, x):

        x = np.asarray(x)
        z = (np.log(x) - self.mu) / (self.sigma * np.sqrt(2))
        return np.where(
            x > 0, 
            0.5 * (1.0 + _erf_vec(z)), 
            0.0
        )

    @property
    def mean(self) -> float:

        return math.exp(self.mu + self.sigma ** 2 / 2)

    @property
    def var(self) -> float:

        return (math.exp(self.sigma ** 2) - 1) * math.exp(2 * self.mu + self.sigma ** 2)


class Weibull(Distribution):
    def __init__(self, shape: float, scale: float = 1.0):

        if shape <= 0 or scale <= 0:
            raise ValueError("shape and scale must be > 0")
        self.shape = shape
        self.scale = scale

    def sample(self, size, rng=None):

        return self.scale * _get_rng(rng).weibull(self.shape, size)

    def pdf(self, x):

        x = np.asarray(x)
        k, l = self.shape, self.scale
        val = (k / l) * (x / l) ** (k - 1) * np.exp(-(x / l) ** k)
        return np.where(x >= 0, val, 0.0)

    def cdf(self, x):

        x = np.asarray(x)
        return np.where(
            x >= 0, 
            1.0 - np.exp(-(x / self.scale) ** self.shape), 
            0.0
        )

    @property
    def mean(self) -> float:

        return self.scale * math.gamma(1 + 1 / self.shape)

    @property
    def var(self) -> float:

        term1 = math.gamma(1 + 2 / self.shape)
        term2 = math.gamma(1 + 1 / self.shape) ** 2
        return self.scale ** 2 * (term1 - term2)


class ChiSquared(Distribution):
    def __init__(self, df: float):

        if df <= 0:
            raise ValueError("df must be > 0")
        self.df = df

    def sample(self, size, rng=None):

        return _get_rng(rng).chisquare(self.df, size)

    def pdf(self, x):

        x = np.asarray(x)
        num = x ** (self.df / 2 - 1) * np.exp(-x / 2)
        den = 2 ** (self.df / 2) * math.gamma(self.df / 2)
        return np.where(x > 0, num / den, 0.0)

    def cdf(self, x):

        x = np.asarray(x)
        func = lambda v: _regularized_gamma_p(self.df / 2, v / 2) if v > 0 else 0.0
        return np.vectorize(func)(x)

    @property
    def mean(self) -> float:

        return self.df

    @property
    def var(self) -> float:

        return 2 * self.df


class StudentsT(Distribution):
    def __init__(self, df: float):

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


class MultivariateNormal(Distribution):
    def __init__(self, mean: np.ndarray | list[float], cov: np.ndarray | list[list[float]]):

        self.mean_vec = np.asarray(mean, dtype=float)
        self.cov_mat = np.asarray(cov, dtype=float)
        
        if self.mean_vec.ndim != 1:
            raise ValueError("mean must be a 1D array")
        if self.cov_mat.shape != (len(self.mean_vec), len(self.mean_vec)):
            raise ValueError("cov must be a square matrix matching mean dimension")
            
        self._inv_cov = np.linalg.inv(self.cov_mat)
        self._det_cov = np.linalg.det(self.cov_mat)
        self._dim = len(self.mean_vec)

    def sample(self, size, rng=None):

        return _get_rng(rng).multivariate_normal(self.mean_vec, self.cov_mat, size)

    def pdf(self, x):

        x = np.atleast_2d(x)
        diff = x - self.mean_vec
        exponent = -0.5 * np.sum(diff @ self._inv_cov * diff, axis=1)
        norm_const = 1.0 / np.sqrt((2 * np.pi) ** self._dim * self._det_cov)
        return norm_const * np.exp(exponent)

    def cdf(self, x):

        raise NotImplementedError("Multivariate CDF requires numerical integration.")

    @property
    def mean(self) -> np.ndarray:

        return self.mean_vec

    @property
    def var(self) -> np.ndarray:

        return np.diag(self.cov_mat)


# ==========================================
# Discrete Distributions
# ==========================================

class Binomial(Distribution):
    def __init__(self, n: int, p: float):

        if n < 1 or not (0 <= p <= 1):
            raise ValueError("Require n >= 1 and 0 <= p <= 1")
        self.n = n
        self.p = p

    def sample(self, size, rng=None):

        return _get_rng(rng).binomial(self.n, self.p, size)

    def pdf(self, x):

        x = np.asarray(x)
        
        # Use log-gamma to prevent overflow with large n
        log_pmf = (
            np.vectorize(math.lgamma)(self.n + 1)
            - np.vectorize(math.lgamma)(x + 1)
            - np.vectorize(math.lgamma)(self.n - x + 1)
            + x * np.log(self.p)
            + (self.n - x) * np.log(1 - self.p)
        )
        
        valid = (x >= 0) & (x <= self.n) & (x == np.floor(x))
        return np.where(valid, np.exp(log_pmf), 0.0)

    def cdf(self, x):

        x = np.asarray(x)
        
        def _binom_cdf(k):
            if k < 0:
                return 0.0
            return sum(self.pdf(i) for i in range(int(k) + 1))
            
        return np.vectorize(_binom_cdf)(x)

    @property
    def mean(self) -> float:

        return self.n * self.p

    @property
    def var(self) -> float:

        return self.n * self.p * (1 - self.p)


class Poisson(Distribution):
    def __init__(self, lam: float):

        if lam <= 0:
            raise ValueError("lam must be > 0")
        self.lam = lam

    def sample(self, size, rng=None):

        return _get_rng(rng).poisson(self.lam, size)

    def pdf(self, x):

        x = np.asarray(x)
        
        log_pmf = (
            x * np.log(self.lam) 
            - self.lam 
            - np.vectorize(math.lgamma)(x + 1)
        )
        
        valid = (x >= 0) & (x == np.floor(x))
        return np.where(valid, np.exp(log_pmf), 0.0)

    def cdf(self, x):

        x = np.asarray(x)
        
        def _pois_cdf(k):
            if k < 0:
                return 0.0
            return sum(self.pdf(i) for i in range(int(k) + 1))
            
        return np.vectorize(_pois_cdf)(x)

    @property
    def mean(self) -> float:

        return self.lam

    @property
    def var(self) -> float:

        return self.lam


# ==========================================
# Empirical Distribution
# ==========================================

class Empirical(Distribution):
    """Kernel Density Estimation (KDE) for PDF and step-function for CDF."""
    
    def __init__(self, data: np.ndarray):

        self.data = np.sort(np.asarray(data, dtype=float))
        if len(self.data) < 2:
            raise ValueError("Empirical distribution requires at least 2 data points")
            
        # Scott's rule for bandwidth
        self.bandwidth = 1.06 * np.std(self.data, ddof=1) * len(self.data) ** (-1 / 5)

    def sample(self, size, rng=None):

        return _get_rng(rng).choice(self.data, size=size, replace=True)

    def pdf(self, x):

        """Gaussian KDE."""
        x_arr = np.atleast_1d(x)
        
        # Broadcasting: (M, 1) - (1, N) -> (M, N)
        diff = (x_arr[:, None] - self.data[None, :]) / self.bandwidth
        kernels = np.exp(-0.5 * diff ** 2) / (self.bandwidth * np.sqrt(2 * np.pi))
        
        result = np.mean(kernels, axis=1)
        return result if len(result) > 1 else result[0]

    def cdf(self, x):

        x_arr = np.atleast_1d(x)
        return np.searchsorted(self.data, x_arr, side="right") / len(self.data)

    @property
    def mean(self) -> float:

        return float(np.mean(self.data))

    @property
    def var(self) -> float:

        return float(np.var(self.data, ddof=1))