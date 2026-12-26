"""Stochastic optimisation algorithms and utilities.

This module provides optimisation methods for objectives evaluated through
simulation or other random processes. It includes stochastic gradient
approximations, sample-average methods, candidate comparison tools,
response-surface modelling, variance reduction, risk-sensitive optimisation,
and Bayesian optimisation for seeded simulation objectives.

A :data:`StochasticObjective` accepts a candidate vector and a NumPy random
number generator, and returns one real objective value. Reusing scenario
seeds enables reproducible and paired comparisons across candidates.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import (
    Array,
    OptimisationConfig,
    OptimisationResult,
    Optimiser,
)

from .derivative_free import BayesianOptimisation

StochasticObjective = Callable[[Array, np.random.Generator], float]
GradientFunction = Callable[[Array], Array]

# Validation and objective evaluation

def _validate_samples(samples: int) -> int:
    """Validate and return a positive integer sample count."""
    if (
        isinstance(samples, (bool, np.bool_))
        or not isinstance(samples, (int, np.integer))
        or samples <= 0
    ):
        raise ValueError("samples must be a positive integer.")
    return int(samples)


def _validate_point(x: Array, name: str = "x") -> Array:
    """Return a finite, non-empty, one-dimensional real vector."""
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric vector.") from exc

    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values.")

    try:
        point = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric vector.") from exc

    if point.ndim != 1 or point.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector.")
    if not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must contain only finite values.")

    return point.copy()


def _validate_positive_finite(value: float, name: str) -> float:
    """Validate a strictly positive finite real scalar."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite scalar.")
    try:
        raw = np.asarray(value)
        if raw.ndim != 0 or np.iscomplexobj(raw):
            raise ValueError
        result = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive finite scalar.") from exc

    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite scalar.")
    return result


def _validate_nonnegative_finite(value: float, name: str) -> float:
    """Validate a non-negative finite real scalar."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative finite scalar.")
    try:
        raw = np.asarray(value)
        if raw.ndim != 0 or np.iscomplexobj(raw):
            raise ValueError
        result = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a non-negative finite scalar."
        ) from exc

    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a non-negative finite scalar.")
    return result


def _evaluate_stochastic_objective(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
) -> float:
    """Evaluate a stochastic objective and require a finite real scalar."""
    if not callable(objective):
        raise ValueError("objective must be callable.")

    point = _validate_point(x)

    try:
        raw = np.asarray(objective(point.copy(), rng))
    except Exception:
        raise

    if raw.ndim != 0 or np.iscomplexobj(raw):
        raise FloatingPointError(
            "The stochastic objective must return a real scalar."
        )

    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FloatingPointError(
            "The stochastic objective must return a real scalar."
        ) from exc

    if not np.isfinite(value):
        raise FloatingPointError(
            "The stochastic objective returned a non-finite value."
        )
    return value


def _evaluate_samples(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
    samples: int,
) -> Array:
    """Evaluate an objective repeatedly using one advancing generator."""
    count = _validate_samples(samples)
    point = _validate_point(x)

    values = np.empty(count, dtype=float)
    for i in range(count):
        values[i] = _evaluate_stochastic_objective(objective, point, rng)
    return values


def _mean_objective(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
    samples: int,
) -> float:
    """Estimate the expected objective using Monte Carlo samples."""
    return float(np.mean(_evaluate_samples(objective, x, rng, samples)))


def _evaluate_seeded_samples(
    objective: StochasticObjective,
    x: Array,
    seeds: Sequence[int],
) -> Array:
    """Evaluate using a fixed set of independent, reproducible scenarios."""
    point = _validate_point(x)
    values = np.empty(len(seeds), dtype=float)

    for i, seed in enumerate(seeds):
        values[i] = _evaluate_stochastic_objective(
            objective,
            point,
            np.random.default_rng(int(seed)),
        )
    return values


def _numerical_gradient(
    objective: Callable[[Array], float],
    x: Array,
    step: float = 1e-5,
) -> Array:
    """Calculate a central finite-difference gradient."""
    point = _validate_point(x)
    h0 = _validate_positive_finite(step, "step")

    if not callable(objective):
        raise ValueError("objective must be callable.")

    gradient = np.empty_like(point)

    def evaluate(z: Array) -> float:
        raw = np.asarray(objective(z.copy()))
        if raw.ndim != 0 or np.iscomplexobj(raw):
            raise FloatingPointError(
                "The objective must return a real scalar."
            )
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FloatingPointError(
                "The objective must return a real scalar."
            ) from exc
        if not np.isfinite(value):
            raise FloatingPointError(
                "The objective returned a non-finite value."
            )
        return value

    for i in range(point.size):
        h = h0 * max(1.0, abs(point[i]))
        plus = point.copy()
        minus = point.copy()
        plus[i] += h
        minus[i] -= h
        gradient[i] = (evaluate(plus) - evaluate(minus)) / (2.0 * h)

    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError("The numerical gradient is non-finite.")
    return gradient


def _common_random_number_gradient(
    objective: StochasticObjective,
    x: Array,
    rng: np.random.Generator,
    samples: int,
    step: float = 1e-5,
) -> Array:
    """Estimate a gradient with paired scenarios for each finite difference."""
    count = _validate_samples(samples)
    point = _validate_point(x)
    h0 = _validate_positive_finite(step, "step")

    # Reuse each seed for both sides of every coordinate difference.
    seeds = rng.integers(0, np.iinfo(np.uint32).max, size=count, dtype=np.uint32)
    gradient = np.empty_like(point)

    for i in range(point.size):
        h = h0 * max(1.0, abs(point[i]))
        plus = point.copy()
        minus = point.copy()
        plus[i] += h
        minus[i] -= h

        plus_values = _evaluate_seeded_samples(objective, plus, seeds)
        minus_values = _evaluate_seeded_samples(objective, minus, seeds)
        gradient[i] = np.mean(plus_values - minus_values) / (2.0 * h)

    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError("The stochastic gradient is non-finite.")
    return gradient


def _make_result(
    x: Array,
    fun: float,
    iterations: int,
    converged: bool,
    message: str,
    history: list[float],
    metadata: dict | None = None,
) -> OptimisationResult:
    """Construct a consistent optimisation result."""
    return OptimisationResult(
        x=_validate_point(x),
        fun=float(fun),
        iterations=int(iterations),
        converged=bool(converged),
        message=str(message),
        history=list(history),
        metadata={} if metadata is None else dict(metadata),
    )


def _validate_config(config: OptimisationConfig | None) -> OptimisationConfig:
    if config is None:
        return OptimisationConfig()
    if not isinstance(config, OptimisationConfig):
        raise ValueError("config must be an OptimisationConfig.")
    return config


def _rng_from_config(config: OptimisationConfig) -> np.random.Generator:
    return np.random.default_rng(config.seed)

# Stochastic approximation and gradient methods

class StochasticApproximation(Optimiser):
    """Minimise a noisy objective using finite-difference stochastic approximation.

    The gradient estimate uses common random numbers for paired positive and
    negative perturbations. The learning rate diminishes with the iteration
    number according to ``learning_rate / iteration**decay``.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a NumPy random generator,
        and returning one real objective value.
    config:
        Optimisation settings. A default configuration is created when omitted.
    samples_per_iteration:
        Number of paired simulation scenarios used for each gradient estimate
        and objective estimate.
    decay:
        Learning-rate decay exponent. Must be greater than 0.5 and at most 1.

    Raises
    ------
    ValueError
        If the objective, configuration, sample count, or decay is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        samples_per_iteration: int = 20,
        decay: float = 0.6,
    ) -> None:
        """Initialise stochastic approximation.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        config:
            Optimisation settings, or ``None`` to use defaults.
        samples_per_iteration:
            Number of simulation samples used in each estimate.
        decay:
            Exponent controlling the diminishing learning rate.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)
        self.objective = objective
        self.samples_per_iteration = _validate_samples(samples_per_iteration)
        self.decay = _validate_positive_finite(decay, "decay")
        if not 0.5 < self.decay <=  1.0:
            raise ValueError("decay must be greater than 0.5 and at most 1.0.")
        if not callable(objective):
            raise ValueError("objective must be callable.")

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        x = _validate_point(x0)
        rng = _rng_from_config(self.config)
        history: list[float] = []
        converged = False
        gradient_norm = np.inf

        for iteration in range(1, self.config.max_iterations + 1):
            gradient = _common_random_number_gradient(
                self.objective, x, rng, self.samples_per_iteration
            )
            gradient_norm = float(np.linalg.norm(gradient))
            learning_rate = self.config.learning_rate / iteration**self.decay
            x = x - learning_rate * gradient

            value = _mean_objective(
                self.objective, x, rng, self.samples_per_iteration
            )
            history.append(value)

            if gradient_norm <= self.config.tolerance:
                converged = True
                break

        final_value = _mean_objective(
            self.objective, x, rng, self.samples_per_iteration
        )
        return _make_result(
            x, final_value, len(history), converged,
            "Gradient tolerance reached." if converged else "Maximum iterations reached.",
            history,
            {
                "samples_per_iteration": self.samples_per_iteration,
                "decay": self.decay,
                "gradient_norm": gradient_norm,
            },
        )


class SPSA(Optimiser):
    """Minimise a noisy objective using simultaneous perturbation.

    SPSA estimates all gradient components from two objective evaluations per
    iteration, regardless of the number of decision variables. The two
    evaluations use the same scenario seed to reduce comparison noise.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a NumPy random generator.
    config:
        Optimisation settings, or ``None`` to use defaults.
    a:
        Positive gain coefficient for the parameter update.
    c:
        Positive perturbation scale coefficient.
    alpha:
        Positive exponent controlling the gain sequence.
    gamma:
        Positive exponent controlling the perturbation sequence.
    stability_constant:
        Non-negative offset in the gain sequence.

    Raises
    ------
    ValueError
        If the objective or any parameter is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        a: float = 0.1,
        c: float = 0.1,
        alpha: float = 0.602,
        gamma: float = 0.101,
        stability_constant: float = 10.0,
    ) -> None:
        """Initialise the SPSA gain and perturbation schedules.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        config:
            Optimisation settings, or ``None`` to use defaults.
        a:
            Positive update gain coefficient.
        c:
            Positive perturbation scale coefficient.
        alpha:
            Positive gain-sequence exponent.
        gamma:
            Positive perturbation-sequence exponent.
        stability_constant:
            Non-negative stabilising offset in the gain sequence.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)
        self.objective = objective
        self.a = _validate_positive_finite(a, "a")
        self.c = _validate_positive_finite(c, "c")
        self.alpha = _validate_positive_finite(alpha, "alpha")
        self.gamma = _validate_positive_finite(gamma, "gamma")
        self.stability_constant = _validate_nonnegative_finite(
            stability_constant, "stability_constant"
        )
        if not callable(objective):
            raise ValueError("objective must be callable.")

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        x = _validate_point(x0)
        rng = _rng_from_config(self.config)
        history: list[float] = []
        converged = False
        gradient_norm = np.inf

        for k in range(1, self.config.max_iterations + 1):
            ak = self.a / (k + self.stability_constant) ** self.alpha
            ck = self.c / k**self.gamma
            delta = rng.choice(np.array([-1.0, 1.0]), size=x.size)

            seed = int(rng.integers(0, np.iinfo(np.uint32).max))
            scenario_rng_plus = np.random.default_rng(seed)
            scenario_rng_minus = np.random.default_rng(seed)

            y_plus = _evaluate_stochastic_objective(
                self.objective, x + ck * delta, scenario_rng_plus
            )
            y_minus = _evaluate_stochastic_objective(
                self.objective, x - ck * delta, scenario_rng_minus
            )

            gradient = (y_plus - y_minus) / (2.0 * ck * delta)
            gradient_norm = float(np.linalg.norm(gradient))
            x = x - ak * gradient

            value = _mean_objective(self.objective, x, rng, 10)
            history.append(value)

            if gradient_norm <= self.config.tolerance:
                converged = True
                break

        final_value = _mean_objective(self.objective, x, rng, 30)
        return _make_result(
            x, final_value, len(history), converged,
            "Gradient tolerance reached." if converged else "Maximum iterations reached.",
            history,
            {
                "a": self.a,
                "c": self.c,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "gradient_norm": gradient_norm,
            },
        )


class NoisyStochasticGradientDescent(Optimiser):
    """Minimise a simulation objective using noisy finite-difference gradients.

    Each gradient estimate averages paired-scenario finite differences, then
    applies the configured fixed learning rate.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a NumPy random generator.
    config:
        Optimisation settings, or ``None`` to use defaults.
    samples_per_gradient:
        Number of paired scenarios used for each gradient estimate.
    gradient_step:
        Positive finite-difference step size.

    Raises
    ------
    ValueError
        If the objective, configuration, sample count, or step is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        samples_per_gradient: int = 20,
        gradient_step: float = 1e-5,
    ) -> None:
        """Initialise noisy stochastic gradient descent.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        config:
            Optimisation settings, or ``None`` to use defaults.
        samples_per_gradient:
            Number of paired scenarios used for each gradient estimate.
        gradient_step:
            Positive finite-difference step size.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)
        self.objective = objective
        self.samples_per_gradient = _validate_samples(samples_per_gradient)
        self.gradient_step = _validate_positive_finite(
            gradient_step, "gradient_step"
        )
        if not callable(objective):
            raise ValueError("objective must be callable.")

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        x = _validate_point(x0)
        rng = _rng_from_config(self.config)
        history: list[float] = []
        converged = False
        gradient_norm = np.inf

        for _ in range(self.config.max_iterations):
            gradient = _common_random_number_gradient(
                self.objective,
                x,
                rng,
                self.samples_per_gradient,
                self.gradient_step,
            )
            gradient_norm = float(np.linalg.norm(gradient))
            x = x - self.config.learning_rate * gradient
            value = _mean_objective(
                self.objective, x, rng, self.samples_per_gradient
            )
            history.append(value)

            if gradient_norm <= self.config.tolerance:
                converged = True
                break

        final_value = _mean_objective(
            self.objective, x, rng, self.samples_per_gradient
        )
        return _make_result(
            x, final_value, len(history), converged,
            "Gradient tolerance reached." if converged else "Maximum iterations reached.",
            history,
            {
                "samples_per_gradient": self.samples_per_gradient,
                "gradient_step": self.gradient_step,
                "gradient_norm": gradient_norm,
            },
        )

# Sample Average Approximation

class SampleAverageApproximation(Optimiser):
    """Optimise a fixed sample-average approximation of an expected objective.

    A reproducible set of scenario seeds is generated at the start and reused
    for every objective and finite-difference evaluation. This makes the
    sample-average objective deterministic during the optimisation run.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a NumPy random generator.
    config:
        Optimisation settings, or ``None`` to use defaults.
    sample_count:
        Number of fixed scenarios in the sample-average objective.
    finite_difference_step:
        Positive finite-difference step size.

    Raises
    ------
    ValueError
        If the objective, configuration, sample count, or step is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        sample_count: int = 100,
        finite_difference_step: float = 1e-5,
    ) -> None:
        """Initialise the fixed sample-average optimisation problem.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        config:
            Optimisation settings, or ``None`` to use defaults.
        sample_count:
            Number of scenarios held fixed throughout optimisation.
        finite_difference_step:
            Positive finite-difference step size.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)
        self.objective = objective
        self.sample_count = _validate_samples(sample_count)
        self.finite_difference_step = _validate_positive_finite(
            finite_difference_step, "finite_difference_step"
        )
        if not callable(objective):
            raise ValueError("objective must be callable.")

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        x = _validate_point(x0)
        rng = _rng_from_config(self.config)
        seeds = rng.integers(
            0, np.iinfo(np.uint32).max, size=self.sample_count, dtype=np.uint32
        )

        def sample_average(z: Array) -> float:
            return float(np.mean(_evaluate_seeded_samples(self.objective, z, seeds)))

        history: list[float] = []
        converged = False
        gradient_norm = np.inf

        for _ in range(self.config.max_iterations):
            gradient = _numerical_gradient(
                sample_average, x, self.finite_difference_step
            )
            gradient_norm = float(np.linalg.norm(gradient))
            x = x - self.config.learning_rate * gradient
            history.append(sample_average(x))

            if gradient_norm <= self.config.tolerance:
                converged = True
                break

        return _make_result(
            x, sample_average(x), len(history), converged,
            "Gradient tolerance reached." if converged else "Maximum iterations reached.",
            history,
            {
                "sample_count": self.sample_count,
                "scenario_seeds": [int(seed) for seed in seeds],
                "gradient_norm": gradient_norm,
            },
        )

# Ranking, selection and response surfaces

def ranking_and_selection(
    candidates: Sequence[Array],
    objective: StochasticObjective,
    samples_per_candidate: int = 100,
    seed: int | None = None,
) -> dict:
    """Estimate and rank candidate solutions under shared scenarios.

    Every candidate is evaluated using the same generated scenario seeds.
    Candidates are ranked by their estimated mean objective value, with lower
    values treated as better.

    Parameters
    ----------
    candidates:
        Non-empty sequence of finite, one-dimensional candidate vectors. All
        candidates must have the same dimension.
    objective:
        Stochastic objective callable with signature ``objective(x, rng)``.
    samples_per_candidate:
        Number of shared scenarios evaluated for each candidate.
    seed:
        Optional seed used to generate the common scenario seeds.

    Returns
    -------
    dict
        Mapping containing the best candidate index and vector, its estimated
        mean, per-candidate means, standard deviations and standard errors,
        raw sample arrays, and the scenario seeds.

    Raises
    ------
    ValueError
        If candidates are empty or dimensionally inconsistent, the objective
        is not callable, or the sample count is invalid."""
    count = _validate_samples(samples_per_candidate)
    if not callable(objective):
        raise ValueError("objective must be callable.")
    if len(candidates) == 0:
        raise ValueError("candidates must not be empty.")

    points = [_validate_point(candidate, "candidate") for candidate in candidates]
    dimension = points[0].size
    if any(point.size != dimension for point in points):
        raise ValueError("All candidates must have the same dimension.")

    rng = np.random.default_rng(seed)
    seeds = rng.integers(
        0, np.iinfo(np.uint32).max, size=count, dtype=np.uint32
    )

    all_samples = [
        _evaluate_seeded_samples(objective, point, seeds)
        for point in points
    ]
    means = np.asarray([np.mean(values) for values in all_samples])
    standard_deviations = np.asarray(
        [np.std(values, ddof=1) if count > 1 else 0.0 for values in all_samples]
    )
    standard_errors = standard_deviations / np.sqrt(count)
    best_index = int(np.argmin(means))

    return {
        "best_candidate_index": best_index,
        "best_candidate": points[best_index].copy(),
        "estimated_mean": float(means[best_index]),
        "means": means,
        "standard_deviations": standard_deviations,
        "standard_errors": standard_errors,
        "samples": all_samples,
        "scenario_seeds": [int(value) for value in seeds],
    }


class ResponseSurfaceMethodology:
    """Fit and evaluate a quadratic polynomial response surface.

    The fitted model includes an intercept, linear terms, squared terms, and
    pairwise interaction terms. Least squares is used to estimate its
    coefficients.

    The fitted rank and design-matrix condition number are exposed as
    attributes to help assess the quality of the fit."""

    def __init__(self) -> None:
        """Create an unfitted response-surface model.

        The fitted coefficients, input dimension, design-matrix rank, and
        condition number are initially ``None``."""

        self.coefficients: Array | None = None
        self.dimension: int | None = None
        self.rank: int | None = None
        self.condition_number: float | None = None

    @staticmethod
    def _design_matrix(X: Array) -> Array:
        columns = [np.ones(X.shape[0])]
        columns.extend(X[:, i] for i in range(X.shape[1]))
        columns.extend(X[:, i] ** 2 for i in range(X.shape[1]))

        for i in range(X.shape[1]):
            for j in range(i + 1, X.shape[1]):
                columns.append(X[:, i] * X[:, j])

        return np.column_stack(columns)

    def fit(self, X: Array, y: Array) -> "ResponseSurfaceMethodology":
        """Fit the quadratic response surface to training data.

        Parameters
        ----------
        X:
            Two-dimensional array of input observations, with one observation per
            row and one variable per column.
        y:
            One-dimensional array of observed objective values, with one value per
            row of ``X``.

        Returns
        -------
        ResponseSurfaceMethodology
            This fitted instance, allowing method chaining.

        Raises
        ------
        ValueError
            If the arrays are non-numeric, non-finite, empty, or have incompatible
            dimensions."""

        try:
            raw_x = np.asarray(X)
            raw_y = np.asarray(y)
            if np.iscomplexobj(raw_x) or np.iscomplexobj(raw_y):
                raise ValueError("Training data must be real.")
            X_array = np.asarray(raw_x, dtype=float)
            y_array = np.asarray(raw_y, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Training data must be numeric and real.") from exc

        if X_array.ndim != 2 or X_array.shape[0] == 0 or X_array.shape[1] == 0:
            raise ValueError("X must be a non-empty two-dimensional array.")
        if y_array.ndim != 1 or y_array.size != X_array.shape[0]:
            raise ValueError("y must be one-dimensional and match X's rows.")
        if not np.all(np.isfinite(X_array)) or not np.all(np.isfinite(y_array)):
            raise ValueError("Training data must contain only finite values.")

        design = self._design_matrix(X_array)
        coefficients, _, rank, singular_values = np.linalg.lstsq(
            design, y_array, rcond=None
        )
        self.coefficients = coefficients
        self.dimension = X_array.shape[1]
        self.rank = int(rank)
        self.condition_number = (
            float(singular_values[0] / singular_values[-1])
            if singular_values.size and singular_values[-1] > 0
            else float("inf")
        )
        return self

    def predict(self, X: Array) -> Array:
        """Predict response values for new input points.

        Parameters
        ----------
        X:
            One- or two-dimensional array of prediction points. A one-dimensional
            input is treated as a single observation.

        Returns
        -------
        numpy.ndarray
            One-dimensional array of predicted values, including for a single
            input point.

        Raises
        ------
        RuntimeError
            If the response surface has not been fitted.
        ValueError
            If the inputs are non-numeric, non-finite, or have the wrong dimension.
        FloatingPointError
            If prediction produces non-finite values."""

        if self.coefficients is None or self.dimension is None:
            raise RuntimeError("The response surface must be fitted first.")

        try:
            raw = np.asarray(X)
            if np.iscomplexobj(raw):
                raise ValueError("Prediction inputs must be real.")
            values = np.asarray(raw, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Prediction inputs must be numeric and real.") from exc

        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != self.dimension:
            raise ValueError("Prediction input has the wrong dimension.")
        if not np.all(np.isfinite(values)):
            raise ValueError("Prediction inputs must be finite.")

        predictions = self._design_matrix(values) @ self.coefficients
        if not np.all(np.isfinite(predictions)):
            raise FloatingPointError("Response surface produced non-finite predictions.")
        return predictions

# Evolutionary optimisation with noisy fitness

class NoisyEvolutionaryOptimisation(Optimiser):
    """Minimise a noisy objective with a simple elitist evolutionary search.

    The initial population is generated around ``x0``, which is also retained
    as a candidate. Each generation evaluates all candidates on shared
    scenarios, preserves an elite subset, and creates the remaining candidates
    by Gaussian mutation. Search stops after 15 consecutive generations
    without improvement or when the iteration limit is reached.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a NumPy random generator.
    config:
        Optimisation settings, or ``None`` to use defaults.
    population_size:
        Number of candidates in each generation; must be at least two.
    elite_fraction:
        Fraction of the population retained as elites; must be in (0, 1).
    mutation_scale:
        Positive scale applied to Gaussian offspring mutations.
    samples_per_candidate:
        Number of common scenarios used to score each candidate per generation.

    Raises
    ------
    ValueError
        If the objective or any configuration parameter is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        population_size: int = 20,
        elite_fraction: float = 0.2,
        mutation_scale: float = 0.1,
        samples_per_candidate: int = 10,
    ) -> None:
        """Initialise the noisy evolutionary population settings.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        config:
            Optimisation settings, or ``None`` to use defaults.
        population_size:
            Number of candidates per generation; must be at least two.
        elite_fraction:
            Fraction of candidates retained as elites, strictly between zero and one.
        mutation_scale:
            Positive scale of Gaussian mutations.
        samples_per_candidate:
            Number of shared scenarios used to score each candidate.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)

        if not callable(objective):
            raise ValueError("objective must be callable.")

        self.objective = objective
        self.population_size = _validate_samples(population_size)

        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")

        self.elite_fraction = _validate_positive_finite(
            elite_fraction, "elite_fraction"
        )
        if self.elite_fraction >= 1.0:
            raise ValueError("elite_fraction must be less than 1.")

        self.mutation_scale = _validate_positive_finite(
            mutation_scale, "mutation_scale"
        )
        self.samples_per_candidate = _validate_samples(
            samples_per_candidate
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        centre = _validate_point(x0)
        rng = _rng_from_config(self.config)

        # Initialise the population around the supplied starting point.
        population = centre + rng.normal(
            size=(self.population_size, centre.size)
        ) * np.maximum(1.0, np.abs(centre))

        # Preserve the user's initial solution as a candidate.
        population[0] = centre.copy()

        # Always leave at least one slot for a new offspring.
        elite_count = min(
            self.population_size - 1,
            max(
                1,
                int(np.ceil(
                    self.population_size * self.elite_fraction
                )),
            ),
        )

        history: list[float] = []
        best_point = centre.copy()
        best_value = np.inf
        converged = False
        stall_count = 0

        for _ in range(self.config.max_iterations):
            # All candidates in a generation use the same random scenarios.
            seeds = rng.integers(
                0,
                np.iinfo(np.uint32).max,
                size=self.samples_per_candidate,
                dtype=np.uint32,
            )

            scores = np.asarray([
                np.mean(
                    _evaluate_seeded_samples(
                        self.objective, candidate, seeds
                    )
                )
                for candidate in population
            ])

            order = np.argsort(scores)
            elites = population[order[:elite_count]].copy()
            generation_best = float(scores[order[0]])

            if generation_best < best_value:
                best_value = generation_best
                best_point = population[order[0]].copy()
                stall_count = 0
            else:
                stall_count += 1

            history.append(best_value)

            if stall_count >= 15:
                converged = True
                break

            # Carry elites forward and fill the remaining slots with offspring.
            new_population = [point.copy() for point in elites]

            while len(new_population) < self.population_size:
                parent = elites[int(rng.integers(0, len(elites)))]

                child = parent + rng.normal(
                    size=centre.size
                ) * self.mutation_scale * np.maximum(
                    1.0, np.abs(centre)
                )

                new_population.append(child)

            population = np.asarray(new_population)

        # Re-evaluate the best candidate using additional scenarios.
        final_seeds = rng.integers(
            0,
            np.iinfo(np.uint32).max,
            size=max(30, self.samples_per_candidate),
            dtype=np.uint32,
        )

        final_values = _evaluate_seeded_samples(
            self.objective,
            best_point,
            final_seeds,
        )

        return _make_result(
            best_point,
            float(np.mean(final_values)),
            len(history),
            converged,
            "Evolutionary search stopped after repeated non-improvement."
            if converged
            else "Maximum generations reached.",
            history,
            {
                "population_size": self.population_size,
                "elite_fraction": self.elite_fraction,
                "mutation_scale": self.mutation_scale,
                "samples_per_candidate": self.samples_per_candidate,
            },
        )

# Common random numbers and variance reduction

def compare_with_common_random_numbers(
    objective: StochasticObjective,
    candidate_a: Array,
    candidate_b: Array,
    samples: int = 100,
    seed: int | None = None,
) -> dict:
    """Compare two candidates using paired simulation scenarios.

    The same scenario seeds are used to evaluate both candidates. The returned
    statistics are calculated from paired differences, which can have lower
    variance than comparing two independently sampled estimates.

    Parameters
    ----------
    objective:
        Stochastic objective callable with signature ``objective(x, rng)``.
    candidate_a:
        First finite, one-dimensional candidate vector.
    candidate_b:
        Second candidate vector, with the same shape as ``candidate_a``.
    samples:
        Number of paired scenarios.
    seed:
        Optional seed used to generate the scenario seeds.

    Returns
    -------
    dict
        Mapping containing both estimated means, the mean paired difference,
        its sample standard deviation and standard error, and the sample count.

    Raises
    ------
    ValueError
        If either candidate is invalid, their shapes differ, the objective is
        not callable, or ``samples`` is not a positive integer."""
    count = _validate_samples(samples)
    a = _validate_point(candidate_a, "candidate_a")
    b = _validate_point(candidate_b, "candidate_b")
    if a.shape != b.shape:
        raise ValueError("Candidates must have matching dimensions.")
    if not callable(objective):
        raise ValueError("objective must be callable.")

    rng = np.random.default_rng(seed)
    seeds = rng.integers(
        0, np.iinfo(np.uint32).max, size=count, dtype=np.uint32
    )
    values_a = _evaluate_seeded_samples(objective, a, seeds)
    values_b = _evaluate_seeded_samples(objective, b, seeds)
    differences = values_a - values_b

    return {
        "mean_a": float(np.mean(values_a)),
        "mean_b": float(np.mean(values_b)),
        "mean_difference": float(np.mean(differences)),
        "difference_standard_deviation": float(
            np.std(differences, ddof=1) if count > 1 else 0.0
        ),
        "difference_standard_error": float(
            np.std(differences, ddof=1) / np.sqrt(count)
            if count > 1 else 0.0
        ),
        "samples": count,
    }


class VarianceReducedGradient:
    """Provide a control-variate correction for a gradient estimate.

    The estimate is ``current_gradient - reference_gradient_at_current
    + reference_gradient``. This is an SVRG-style control-variate expression;
    the class does not itself calculate any of the input gradients."""

    @staticmethod
    def estimate(
        current_gradient: Array,
        reference_gradient: Array,
        reference_gradient_at_current: Array,
    ) -> Array:
        """Calculate a control-variate corrected gradient estimate.

        Parameters
        ----------
        current_gradient:
            Gradient estimate at the current candidate.
        reference_gradient:
            Reference gradient estimate, typically an average at a snapshot point.
        reference_gradient_at_current:
            Gradient estimate at the current candidate using the reference
            sampling scheme.

        Returns
        -------
        numpy.ndarray
            Corrected gradient vector.

        Raises
        ------
        ValueError
            If an input is not a finite, non-empty real vector or the vectors have
            different shapes."""

        vectors = []
        for value in (
            current_gradient,
            reference_gradient,
            reference_gradient_at_current,
        ):
            vector = _validate_point(value, "gradient")
            vectors.append(vector)

        current, reference, reference_at_current = vectors
        if not (
            current.shape == reference.shape == reference_at_current.shape
        ):
            raise ValueError("All gradient vectors must have matching shapes.")

        # g(x) - g_ref(x) + E[g_ref]
        return current - reference_at_current + reference


class VarianceReducedStochasticGradientDescent(Optimiser):
    """Minimise a stochastic objective using an SVRG-style correction.

    At each epoch, the method estimates a reference gradient at a snapshot
    point, then performs inner updates using paired scenario gradients and a
    control-variate correction.

    This is a finite-difference, simulation-oriented approximation. It does
    not implement the assumptions or convergence guarantees of classical
    finite-sum SVRG.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a NumPy random generator.
    config:
        Optimisation settings, or ``None`` to use defaults.
    samples_per_epoch:
        Number of scenarios used to estimate the reference gradient.
    inner_iterations:
        Number of corrected updates attempted per epoch.
    gradient_step:
        Positive finite-difference step size.

    Raises
    ------
    ValueError
        If the objective or any parameter is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        samples_per_epoch: int = 20,
        inner_iterations: int = 10,
        gradient_step: float = 1e-5,
    ) -> None:
        """Initialise the SVRG-style stochastic gradient optimiser.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        config:
            Optimisation settings, or ``None`` to use defaults.
        samples_per_epoch:
            Number of scenarios used in the reference-gradient estimate.
        inner_iterations:
            Number of corrected updates per epoch.
        gradient_step:
            Positive finite-difference step size.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)

        if not callable(objective):
            raise ValueError("objective must be callable.")

        self.objective = objective
        self.samples_per_epoch = _validate_samples(samples_per_epoch)
        self.inner_iterations = _validate_samples(inner_iterations)
        self.gradient_step = _validate_positive_finite(
            gradient_step, "gradient_step"
        )

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        x = _validate_point(x0)
        rng = _rng_from_config(self.config)

        history: list[float] = []
        converged = False
        gradient_norm = np.inf

        for _ in range(self.config.max_iterations):
            snapshot = x.copy()

            # Estimate the expected gradient at the reference point.
            seeds = rng.integers(
                0,
                np.iinfo(np.uint32).max,
                size=self.samples_per_epoch,
                dtype=np.uint32,
            )

            full_gradient = np.mean(
                [
                    _common_random_number_gradient(
                        self.objective,
                        snapshot,
                        np.random.default_rng(int(seed)),
                        1,
                        self.gradient_step,
                    )
                    for seed in seeds
                ],
                axis=0,
            )

            # Perform inner updates using paired random scenarios.
            for _ in range(self.inner_iterations):
                seed = int(rng.integers(0, np.iinfo(np.uint32).max))

                current_gradient = _common_random_number_gradient(
                    self.objective,
                    x,
                    np.random.default_rng(seed),
                    1,
                    self.gradient_step,
                )

                snapshot_gradient = _common_random_number_gradient(
                    self.objective,
                    snapshot,
                    np.random.default_rng(seed),
                    1,
                    self.gradient_step,
                )

                gradient = VarianceReducedGradient.estimate(
                    current_gradient,
                    full_gradient,
                    snapshot_gradient,
                )

                gradient_norm = float(np.linalg.norm(gradient))
                x = x - self.config.learning_rate * gradient

                if gradient_norm <= self.config.tolerance:
                    converged = True
                    break

            value = _mean_objective(
                self.objective,
                x,
                rng,
                self.samples_per_epoch,
            )
            history.append(value)

            if converged:
                break

        final_value = _mean_objective(
            self.objective,
            x,
            rng,
            self.samples_per_epoch,
        )

        return _make_result(
            x,
            final_value,
            len(history),
            converged,
            "Gradient tolerance reached."
            if converged
            else "Maximum epochs reached.",
            history,
            {
                "samples_per_epoch": self.samples_per_epoch,
                "inner_iterations": self.inner_iterations,
                "gradient_step": self.gradient_step,
                "gradient_norm": gradient_norm,
                "variance_reduction": "SVRG-style",
            },
        )

# Risk-sensitive and uncertainty-aware optimisation

class RobustOptimisation(Optimiser):
    """Minimise mean objective value with a variability penalty.

    The risk-adjusted objective is the sample mean plus ``risk_weight`` times
    the sample standard deviation. The optimisation uses a fixed set of
    scenario seeds and numerical finite-difference gradients.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a NumPy random generator.
    config:
        Optimisation settings, or ``None`` to use defaults.
    samples:
        Number of scenarios used to estimate mean and variability.
    risk_weight:
        Non-negative weight applied to the standard-deviation penalty.

    Raises
    ------
    ValueError
        If the objective, configuration, sample count, or risk weight is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        config: OptimisationConfig | None = None,
        samples: int = 100,
        risk_weight: float = 1.0,
    ) -> None:
        """Initialise the risk-adjusted stochastic optimiser.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        config:
            Optimisation settings, or ``None`` to use defaults.
        samples:
            Number of simulation scenarios used in risk estimates.
        risk_weight:
            Non-negative multiplier for the standard-deviation penalty.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)
        self.objective = objective
        self.samples = _validate_samples(samples)
        self.risk_weight = _validate_nonnegative_finite(
            risk_weight, "risk_weight"
        )
        if not callable(objective):
            raise ValueError("objective must be callable.")

    def evaluate_risk(self, x: Array) -> dict:
        """Estimate mean, variability, and risk-adjusted performance at a point.

        Parameters
        ----------
        x:
            Candidate vector to evaluate.

        Returns
        -------
        dict
            Mapping with ``mean``, ``standard_deviation``, and
            ``risk_adjusted_value`` (mean plus weighted standard deviation).

        Raises
        ------
        ValueError
            If ``x`` is invalid.
        FloatingPointError
            If an objective evaluation is invalid."""

        point = _validate_point(x)
        values = _evaluate_samples(
            self.objective, point, np.random.default_rng(self.config.seed),
            self.samples,
        )
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1) if self.samples > 1 else 0.0)
        return {
            "mean": mean,
            "standard_deviation": std,
            "risk_adjusted_value": mean + self.risk_weight * std,
        }

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        x = _validate_point(x0)
        rng = _rng_from_config(self.config)
        seeds = rng.integers(
            0, np.iinfo(np.uint32).max, size=self.samples, dtype=np.uint32
        )

        def risk_objective(z: Array) -> float:
            values = _evaluate_seeded_samples(self.objective, z, seeds)
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1) if self.samples > 1 else 0.0)
            return mean + self.risk_weight * std

        history: list[float] = []
        converged = False
        gradient_norm = np.inf

        for _ in range(self.config.max_iterations):
            gradient = _numerical_gradient(risk_objective, x)
            gradient_norm = float(np.linalg.norm(gradient))
            x = x - self.config.learning_rate * gradient
            history.append(risk_objective(x))

            if gradient_norm <= self.config.tolerance:
                converged = True
                break

        return _make_result(
            x, risk_objective(x), len(history), converged,
            "Gradient tolerance reached." if converged else "Maximum iterations reached.",
            history,
            {
                "samples": self.samples,
                "risk_weight": self.risk_weight,
                "gradient_norm": gradient_norm,
            },
        )


class OptimisationUnderUncertainty(Optimiser):
    """Optimise performance over a generated set of scenarios.

    The scenario generator creates a fixed scenario set for each optimisation
    run. The objective is evaluated for each scenario, and the optimiser
    minimises the sample mean plus ``risk_weight`` times the sample standard
    deviation.

    Parameters
    ----------
    objective:
        Callable accepting a candidate vector and a scenario, returning a
        real scalar objective value.
    scenario_generator:
        Callable accepting a NumPy random generator and returning one scenario.
    config:
        Optimisation settings, or ``None`` to use defaults.
    scenario_count:
        Number of scenarios generated once and reused during optimisation.
    risk_weight:
        Non-negative weight applied to the standard-deviation penalty.

    Raises
    ------
    ValueError
        If either callable or any parameter is invalid."""

    def __init__(
        self,
        objective: Callable[[Array, object], float],
        scenario_generator: Callable[[np.random.Generator], object],
        config: OptimisationConfig | None = None,
        scenario_count: int = 100,
        risk_weight: float = 0.0,
    ) -> None:
        """Initialise optimisation under uncertainty.

        Parameters
        ----------
        objective:
            Callable with signature ``objective(x, scenario)``.
        scenario_generator:
            Callable accepting a NumPy random generator and returning a scenario.
        config:
            Optimisation settings, or ``None`` to use defaults.
        scenario_count:
            Number of scenarios generated and held fixed during optimisation.
        risk_weight:
            Non-negative multiplier for the standard-deviation penalty.

        Raises
        ------
        ValueError
            If an argument fails validation."""

        self.config = _validate_config(config)
        self.objective = objective
        self.scenario_generator = scenario_generator
        self.scenario_count = _validate_samples(scenario_count)
        self.risk_weight = _validate_nonnegative_finite(
            risk_weight, "risk_weight"
        )
        if not callable(objective):
            raise ValueError("objective must be callable.")
        if not callable(scenario_generator):
            raise ValueError("scenario_generator must be callable.")

    def _generate_scenarios(self) -> list:
        rng = _rng_from_config(self.config)
        scenarios = [
            self.scenario_generator(rng)
            for _ in range(self.scenario_count)
        ]
        if not scenarios:
            raise ValueError("At least one scenario is required.")
        return scenarios

    def evaluate_scenarios(
        self,
        x: Array,
        scenarios: Sequence,
    ) -> dict:
        """Evaluate a candidate across an explicit set of scenarios.

        Parameters
        ----------
        x:
            Candidate vector to evaluate.
        scenarios:
            Non-empty sequence of scenario objects.

        Returns
        -------
        dict
            Mapping with the sample mean, sample standard deviation, and
            risk-adjusted value.

        Raises
        ------
        ValueError
            If the candidate is invalid or ``scenarios`` is empty.
        FloatingPointError
            If a scenario objective does not return a finite real scalar."""

        point = _validate_point(x)
        if len(scenarios) == 0:
            raise ValueError("scenarios must not be empty.")

        values = np.empty(len(scenarios), dtype=float)
        for i, scenario in enumerate(scenarios):
            raw = np.asarray(self.objective(point.copy(), scenario))
            if raw.ndim != 0 or np.iscomplexobj(raw):
                raise FloatingPointError(
                    "The scenario objective must return a real scalar."
                )
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise FloatingPointError(
                    "The scenario objective must return a real scalar."
                ) from exc
            if not np.isfinite(value):
                raise FloatingPointError(
                    "The scenario objective returned a non-finite value."
                )
            values[i] = value

        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1) if len(values) > 1 else 0.0)
        return {
            "mean": mean,
            "standard_deviation": std,
            "risk_adjusted_value": mean + self.risk_weight * std,
        }

    def minimise(self, x0: Array) -> OptimisationResult:
        """Minimise the expected objective from an initial candidate.

        Parameters
        ----------
        x0:
            Initial one-dimensional candidate vector.

        Returns
        -------
        OptimisationResult
            Best final candidate, its estimated objective value, iteration history,
            convergence status, and algorithm metadata.

        Raises
        ------
        ValueError
            If ``x0`` is not a finite, non-empty real vector.
        FloatingPointError
            If an objective evaluation or numerical gradient is invalid."""

        x = _validate_point(x0)
        scenarios = self._generate_scenarios()

        def scenario_objective(z: Array) -> float:
            return self.evaluate_scenarios(z, scenarios)["risk_adjusted_value"]

        history: list[float] = []
        converged = False
        gradient_norm = np.inf

        for _ in range(self.config.max_iterations):
            gradient = _numerical_gradient(scenario_objective, x)
            gradient_norm = float(np.linalg.norm(gradient))
            x = x - self.config.learning_rate * gradient
            history.append(scenario_objective(x))

            if gradient_norm <= self.config.tolerance:
                converged = True
                break

        return _make_result(
            x, scenario_objective(x), len(history), converged,
            "Gradient tolerance reached." if converged else "Maximum iterations reached.",
            history,
            {
                "scenario_count": len(scenarios),
                "risk_weight": self.risk_weight,
                "gradient_norm": gradient_norm,
            },
        )

# Bayesian optimisation for stochastic simulation objectives

class BayesianOptimisationOfSimulation:
    """Apply Bayesian optimisation to a seeded simulation objective.

    A fixed set of scenario seeds is generated at construction and reused for
    every objective evaluation. The underlying Bayesian optimiser therefore
    sees a deterministic sample-average objective during a run.

    Parameters
    ----------
    objective:
        Stochastic objective callable with signature ``objective(x, rng)``.
    bounds:
        Finite lower and upper bound for each decision variable.
    samples_per_evaluation:
        Number of fixed scenarios averaged for each objective evaluation.
    initial_points:
        Number of initial points passed to the underlying Bayesian optimiser.
    candidate_count:
        Number of candidate points considered by the underlying optimiser.
    config:
        Optimisation settings, or ``None`` to use defaults.

    Raises
    ------
    ValueError
        If the objective, bounds, or any count is invalid."""

    def __init__(
        self,
        objective: StochasticObjective,
        bounds: Sequence[tuple[float, float]],
        samples_per_evaluation: int = 30,
        initial_points: int = 5,
        candidate_count: int = 1000,
        config: OptimisationConfig | None = None,
    ) -> None:
        """Initialise Bayesian optimisation for a seeded simulation objective.

        Parameters
        ----------
        objective:
            Stochastic objective callable with signature ``objective(x, rng)``.
        bounds:
            Sequence of finite ``(lower, upper)`` pairs, one per variable, with
            each lower bound strictly below its upper bound.
        samples_per_evaluation:
            Number of fixed scenarios averaged per objective evaluation.
        initial_points:
            Number of initial points used by the underlying Bayesian optimiser.
        candidate_count:
            Number of acquisition candidates considered per iteration.
        config:
            Optimisation settings, or ``None`` to use defaults.

        Raises
        ------
        ValueError
            If the objective, bounds, or any count is invalid."""

        self.config = _validate_config(config)
        self.objective = objective
        self.bounds = list(bounds)

        self.samples_per_evaluation = _validate_samples(
            samples_per_evaluation
        )
        self.initial_points = _validate_samples(initial_points)
        self.candidate_count = _validate_samples(candidate_count)

        if not callable(objective):
            raise ValueError("objective must be callable.")

        if not self.bounds:
            raise ValueError("bounds must not be empty.")

        validated_bounds = []

        for pair in self.bounds:
            if len(pair) != 2:
                raise ValueError(
                    "Each bound must contain a lower and upper value."
                )

            lower = float(pair[0])
            upper = float(pair[1])

            if (
                not np.isfinite(lower)
                or not np.isfinite(upper)
                or lower >= upper
            ):
                raise ValueError(
                    "Each bound must be finite with lower < upper."
                )

            validated_bounds.append((lower, upper))

        self.bounds = validated_bounds

        rng = _rng_from_config(self.config)
        self.scenario_seeds = rng.integers(
            0,
            np.iinfo(np.uint32).max,
            size=self.samples_per_evaluation,
            dtype=np.uint32,
        )

    def minimise(
        self,
        x0: Array | None = None,
    ) -> OptimisationResult:
        """Run Bayesian optimisation of the fixed sample-average objective.

        Parameters
        ----------
        x0:
            Optional initial candidate. If supplied, it is passed to the underlying
            Bayesian optimiser.

        Returns
        -------
        OptimisationResult
            Result from the underlying Bayesian optimiser, augmented with the
            scenario count, common-random-number flag, and scenario seeds.

        Raises
        ------
        ValueError
            If ``x0`` is invalid for the underlying optimiser.
        FloatingPointError
            If a simulation objective evaluation is invalid."""

        def sample_average_objective(x: Array) -> float:
            values = []

            for seed in self.scenario_seeds:
                rng = np.random.default_rng(int(seed))
                value = self.objective(x, rng)
                values.append(value)

            return float(np.mean(values))

        bounds = (
            np.array([pair[0] for pair in self.bounds]),
            np.array([pair[1] for pair in self.bounds]),
        )

        optimiser = BayesianOptimisation(
            objective=sample_average_objective,
            bounds=bounds,
            initial_points=self.initial_points,
            candidate_count=self.candidate_count,
            config=self.config,
        )

        result = optimiser.minimise(x0)

        result.metadata.update({
            "samples_per_evaluation": self.samples_per_evaluation,
            "common_random_numbers": True,
            "scenario_seeds": self.scenario_seeds.tolist(),
        })

        return result
