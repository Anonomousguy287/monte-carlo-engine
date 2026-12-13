
import numpy as np
import pytest

from montecarlo.optimisation.base import OptimisationConfig, OptimisationResult
from montecarlo.optimisation.gradient_based import (
    Adagrad,
    Adam,
    AdamW,
    BFGS,
    ConjugateGradient,
    CoordinateDescent,
    GradientDescent,
    LBFGS,
    MiniBatchGradientDescent,
    Momentum,
    NesterovAcceleratedGradient,
    NewtonMethod,
    RMSProp,
    StochasticGradientDescent,
    numerical_gradient,
    numerical_hessian,
)


# ============================================================
# Shared test utilities
# ============================================================


def quadratic(x):
    x = np.asarray(x, dtype=float)
    return float(np.sum(x**2))


def shifted_quadratic(x):
    x = np.asarray(x, dtype=float)
    return float(np.sum((x - 2.0) ** 2))


def rosenbrock(x):
    x = np.asarray(x, dtype=float)
    return float(
        100.0 * (x[1] - x[0] ** 2) ** 2
        + (1.0 - x[0]) ** 2
    )


def stochastic_gradient(x, sample_index):
    return 2.0 * np.asarray(x, dtype=float)


def minibatch_gradient(x, batch_indices):
    return 2.0 * np.asarray(x, dtype=float)


def make_config(
    learning_rate=0.05,
    max_iterations=500,
    tolerance=1e-8,
    seed=42,
):
    return OptimisationConfig(
        learning_rate=learning_rate,
        max_iterations=max_iterations,
        tolerance=tolerance,
        seed=seed,
    )


def assert_valid_result(result):
    assert isinstance(result, OptimisationResult)
    assert isinstance(result.x, np.ndarray)
    assert result.x.ndim == 1
    assert np.all(np.isfinite(result.x))
    assert isinstance(result.fun, float)
    assert np.isfinite(result.fun)
    assert isinstance(result.iterations, int)
    assert result.iterations >= 0
    assert isinstance(result.converged, bool)
    assert isinstance(result.message, str)
    assert isinstance(result.history, list)
    assert all(np.isfinite(value) for value in result.history)


# ============================================================
# Numerical gradient
# ============================================================


class TestNumericalGradient:

    def test_calculates_quadratic_gradient(self):
        x = np.array([1.0, 2.0, 3.0])

        gradient = numerical_gradient(quadratic, x)

        np.testing.assert_allclose(
            gradient,
            [2.0, 4.0, 6.0],
            atol=1e-5,
        )

    def test_calculates_linear_gradient(self):
        objective = lambda x: float(3.0 * x[0] + 4.0 * x[1])

        gradient = numerical_gradient(
            objective,
            np.array([1.0, 2.0]),
        )

        np.testing.assert_allclose(
            gradient,
            [3.0, 4.0],
            atol=1e-6,
        )

    def test_calculates_single_variable_gradient(self):
        gradient = numerical_gradient(
            lambda x: float(x[0] ** 2),
            np.array([3.0]),
        )

        np.testing.assert_allclose(gradient, [6.0], atol=1e-5)

    def test_accepts_custom_epsilon(self):
        gradient = numerical_gradient(
            quadratic,
            np.array([1.0, 2.0]),
            epsilon=1e-5,
        )

        np.testing.assert_allclose(
            gradient,
            [2.0, 4.0],
            atol=1e-5,
        )

    def test_returns_numpy_array(self):
        result = numerical_gradient(quadratic, np.array([1.0, 2.0]))
        assert isinstance(result, np.ndarray)

    def test_does_not_modify_input(self):
        x = np.array([1.0, 2.0])
        original = x.copy()

        numerical_gradient(quadratic, x)

        np.testing.assert_array_equal(x, original)

    def test_rejects_multidimensional_input(self):
        with pytest.raises(ValueError):
            numerical_gradient(
                quadratic,
                np.array([[1.0, 2.0], [3.0, 4.0]]),
            )

    @pytest.mark.parametrize(
        "x",
        [
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
        ],
    )
    def test_rejects_non_finite_input(self, x):
        with pytest.raises(ValueError):
            numerical_gradient(quadratic, x)

    @pytest.mark.parametrize(
        "epsilon",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_rejects_invalid_epsilon(self, epsilon):
        with pytest.raises(ValueError):
            numerical_gradient(
                quadratic,
                np.array([1.0]),
                epsilon=epsilon,
            )

    def test_rejects_non_finite_objective(self):
        with pytest.raises(ValueError):
            numerical_gradient(
                lambda x: float("nan"),
                np.array([1.0]),
            )

    def test_rejects_non_callable_objective(self):
        with pytest.raises(TypeError):
            numerical_gradient(
                None,
                np.array([1.0]),
            )

    def test_rejects_empty_vector(self):
        with pytest.raises(ValueError):
            numerical_gradient(
                quadratic,
                np.array([], dtype=float),
            )


# ============================================================
# Numerical Hessian
# ============================================================


class TestNumericalHessian:

    def test_calculates_quadratic_hessian(self):
        hessian = numerical_hessian(
            quadratic,
            np.array([1.0, 2.0]),
        )

        np.testing.assert_allclose(
            hessian,
            2.0 * np.eye(2),
            atol=1e-3,
        )

    def test_returns_square_matrix(self):
        hessian = numerical_hessian(
            quadratic,
            np.array([1.0, 2.0, 3.0]),
        )

        assert hessian.shape == (3, 3)

    def test_hessian_is_symmetric(self):
        hessian = numerical_hessian(
            rosenbrock,
            np.array([1.0, 1.0]),
        )

        np.testing.assert_allclose(
            hessian,
            hessian.T,
            atol=1e-10,
        )

    def test_does_not_modify_input(self):
        x = np.array([1.0, 2.0])
        original = x.copy()

        numerical_hessian(quadratic, x)

        np.testing.assert_array_equal(x, original)

    def test_rejects_invalid_epsilon(self):
        with pytest.raises(ValueError):
            numerical_hessian(
                quadratic,
                np.array([1.0]),
                epsilon=0.0,
            )


# ============================================================
# Gradient Descent
# ============================================================


class TestGradientDescent:

    def make_optimiser(self, **kwargs):
        return GradientDescent(
            quadratic,
            config=make_config(**kwargs),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert result.fun < 1e-5
        np.testing.assert_allclose(result.x, [0.0, 0.0], atol=1e-2)

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0])
        )

        assert_valid_result(result)

    def test_history_generally_decreases(self):
        result = self.make_optimiser(max_iterations=20).minimise(
            np.array([2.0, 2.0])
        )

        assert result.history[-1] < result.history[0]

    def test_detects_convergence_at_minimum(self):
        result = self.make_optimiser().minimise(
            np.array([0.0, 0.0])
        )

        assert result.converged
        assert result.iterations == 0

    def test_stops_at_maximum_iterations(self):
        result = self.make_optimiser(
            learning_rate=0.001,
            max_iterations=2,
            tolerance=1e-15,
        ).minimise(np.array([10.0, 10.0]))

        assert not result.converged
        assert result.iterations == 2
        assert result.message == "Maximum iterations reached."

    @pytest.mark.parametrize(
        "x0",
        [
            np.array([[1.0, 2.0]]),
            np.array([np.nan]),
            np.array([np.inf]),
        ],
    )
    def test_rejects_invalid_initial_point(self, x0):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(x0)

    def test_does_not_modify_initial_point(self):
        x0 = np.array([2.0, 3.0])
        original = x0.copy()

        self.make_optimiser().minimise(x0)

        np.testing.assert_array_equal(x0, original)


# ============================================================
# Stochastic Gradient Descent
# ============================================================


class TestStochasticGradientDescent:

    def make_optimiser(self, **kwargs):
        defaults = {
            "objective": quadratic,
            "sample_count": 10,
            "gradient_function": stochastic_gradient,
            "config": make_config(),
        }
        defaults.update(kwargs)
        return StochasticGradientDescent(**defaults)

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert result.fun < 1e-5

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0])
        )

        assert_valid_result(result)

    def test_uses_valid_sample_indices(self):
        received = []

        def gradient(x, index):
            received.append(index)
            return 2.0 * x

        self.make_optimiser(
            gradient_function=gradient
        ).minimise(np.array([1.0]))

        assert received
        assert all(0 <= i < 10 for i in received)

    def test_reproducible_with_same_seed(self):
        config = make_config(seed=123)

        first = self.make_optimiser(
            config=config
        ).minimise(np.array([1.0, 2.0]))

        second = self.make_optimiser(
            config=config
        ).minimise(np.array([1.0, 2.0]))

        np.testing.assert_allclose(first.x, second.x)
        assert first.history == pytest.approx(second.history)

    @pytest.mark.parametrize("count", [0, -1, 1.5, True])
    def test_rejects_invalid_sample_count(self, count):
        with pytest.raises(ValueError):
            self.make_optimiser(sample_count=count)

    def test_rejects_non_callable_gradient(self):
        with pytest.raises(TypeError):
            self.make_optimiser(gradient_function=None)

    def test_rejects_wrong_gradient_shape(self):
        optimiser = self.make_optimiser(
            gradient_function=lambda x, i: np.array([1.0, 2.0])
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([1.0]))

    def test_rejects_non_finite_gradient(self):
        optimiser = self.make_optimiser(
            gradient_function=lambda x, i: np.array([np.nan])
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([1.0]))

    def test_stops_at_maximum_iterations(self):
        optimiser = self.make_optimiser(
            gradient_function=lambda x, i: np.ones_like(x),
            config=make_config(
                learning_rate=0.1,
                max_iterations=3,
                tolerance=1e-12,
            ),
        )

        result = optimiser.minimise(np.array([10.0]))

        assert result.iterations == 3
        assert not result.converged


# ============================================================
# Mini-batch Gradient Descent
# ============================================================


class TestMiniBatchGradientDescent:

    def make_optimiser(self, **kwargs):
        defaults = {
            "objective": quadratic,
            "sample_count": 10,
            "batch_size": 4,
            "gradient_function": minibatch_gradient,
            "config": make_config(),
        }
        defaults.update(kwargs)
        return MiniBatchGradientDescent(**defaults)

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert result.fun < 1e-5

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0])
        )

        assert_valid_result(result)

    def test_passes_valid_batch_indices(self):
        batches = []

        def gradient(x, indices):
            batches.append(indices.copy())
            return 2.0 * x

        self.make_optimiser(
            gradient_function=gradient
        ).minimise(np.array([1.0]))

        assert batches

        for indices in batches:
            assert len(indices) == 4
            assert len(np.unique(indices)) == 4
            assert np.all(indices >= 0)
            assert np.all(indices < 10)

    def test_reproducible_with_same_seed(self):
        config = make_config(seed=123)

        first = self.make_optimiser(
            config=config
        ).minimise(np.array([1.0, 2.0]))

        second = self.make_optimiser(
            config=config
        ).minimise(np.array([1.0, 2.0]))

        np.testing.assert_allclose(first.x, second.x)
        assert first.history == pytest.approx(second.history)

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            self.make_optimiser(sample_count=0)

    @pytest.mark.parametrize("size", [0, -1, 11])
    def test_rejects_invalid_batch_size(self, size):
        with pytest.raises(ValueError):
            self.make_optimiser(batch_size=size)

    def test_rejects_non_callable_gradient(self):
        with pytest.raises(TypeError):
            self.make_optimiser(gradient_function=None)

    def test_rejects_wrong_gradient_shape(self):
        optimiser = self.make_optimiser(
            gradient_function=lambda x, indices: np.array([1.0, 2.0])
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([1.0]))

    def test_rejects_non_finite_gradient(self):
        optimiser = self.make_optimiser(
            gradient_function=lambda x, indices: np.array([np.inf])
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([1.0]))

    def test_stops_at_maximum_iterations(self):
        optimiser = self.make_optimiser(
            gradient_function=lambda x, indices: np.ones_like(x),
            config=make_config(
                learning_rate=0.1,
                max_iterations=3,
                tolerance=1e-12,
            ),
        )

        result = optimiser.minimise(np.array([10.0]))

        assert result.iterations == 3
        assert not result.converged


# ============================================================
# Momentum
# ============================================================


class TestMomentum:

    def test_minimises_quadratic(self):
        optimiser = Momentum(
            quadratic,
            momentum=0.8,
            config=make_config(learning_rate=0.05),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4

    def test_accepts_zero_momentum(self):
        optimiser = Momentum(quadratic, momentum=0.0)
        assert optimiser.momentum == 0.0

    def test_accepts_momentum_below_one(self):
        optimiser = Momentum(quadratic, momentum=0.999)
        assert optimiser.momentum == pytest.approx(0.999)

    @pytest.mark.parametrize("momentum", [-0.1, 1.0, 1.5])
    def test_rejects_invalid_momentum(self, momentum):
        with pytest.raises(ValueError):
            Momentum(quadratic, momentum=momentum)

    def test_returns_valid_result(self):
        result = Momentum(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 2.0]))

        assert_valid_result(result)


# ============================================================
# Nesterov Accelerated Gradient
# ============================================================


class TestNesterovAcceleratedGradient:

    def test_minimises_quadratic(self):
        optimiser = NesterovAcceleratedGradient(
            quadratic,
            config=make_config(learning_rate=0.05),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4

    def test_returns_valid_result(self):
        result = NesterovAcceleratedGradient(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 2.0]))

        assert_valid_result(result)

    def test_rejects_invalid_initial_point(self):
        optimiser = NesterovAcceleratedGradient(quadratic)

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([np.inf]))


# ============================================================
# Adagrad
# ============================================================


class TestAdagrad:

    def test_minimises_quadratic(self):
        optimiser = Adagrad(
            quadratic,
            config=make_config(learning_rate=0.5),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4

    def test_returns_valid_result(self):
        result = Adagrad(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 2.0]))

        assert_valid_result(result)

    def test_rejects_invalid_initial_point(self):
        with pytest.raises(ValueError):
            Adagrad(quadratic).minimise(np.array([np.nan]))


# ============================================================
# RMSProp
# ============================================================


class TestRMSProp:

    def test_minimises_quadratic(self):
        optimiser = RMSProp(
            quadratic,
            decay_rate=0.9,
            config=make_config(learning_rate=0.1),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4

    def test_accepts_zero_decay_rate(self):
        optimiser = RMSProp(quadratic, decay_rate=0.0)
        assert optimiser.decay_rate == 0.0

    def test_accepts_decay_rate_below_one(self):
        optimiser = RMSProp(quadratic, decay_rate=0.999)
        assert optimiser.decay_rate == pytest.approx(0.999)

    @pytest.mark.parametrize("decay", [-0.1, 1.0, 1.5])
    def test_rejects_invalid_decay_rate(self, decay):
        with pytest.raises(ValueError):
            RMSProp(quadratic, decay_rate=decay)

    def test_returns_valid_result(self):
        result = RMSProp(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 2.0]))

        assert_valid_result(result)


# ============================================================
# Adam
# ============================================================


class TestAdam:

    def test_minimises_quadratic(self):
        optimiser = Adam(
            quadratic,
            config=make_config(learning_rate=0.1),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4

    def test_accepts_custom_beta_values(self):
        optimiser = Adam(quadratic, beta1=0.8, beta2=0.99)

        assert optimiser.beta1 == 0.8
        assert optimiser.beta2 == 0.99

    @pytest.mark.parametrize("beta", [-0.1, 1.0, 1.5])
    def test_rejects_invalid_beta1(self, beta):
        with pytest.raises(ValueError):
            Adam(quadratic, beta1=beta)

    @pytest.mark.parametrize("beta", [-0.1, 1.0, 1.5])
    def test_rejects_invalid_beta2(self, beta):
        with pytest.raises(ValueError):
            Adam(quadratic, beta2=beta)

    def test_rejects_invalid_epsilon(self):
        with pytest.raises(ValueError):
            Adam(quadratic, epsilon=0.0)

    def test_returns_valid_result(self):
        result = Adam(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 2.0]))

        assert_valid_result(result)

    def test_detects_convergence_at_minimum(self):
        result = Adam(
            quadratic,
            config=make_config(),
        ).minimise(np.array([0.0, 0.0]))

        assert result.converged
        assert result.iterations == 0


# ============================================================
# AdamW
# ============================================================


class TestAdamW:

    def test_minimises_quadratic(self):
        optimiser = AdamW(
            quadratic,
            weight_decay=0.01,
            config=make_config(learning_rate=0.1),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4

    def test_accepts_zero_weight_decay(self):
        optimiser = AdamW(quadratic, weight_decay=0.0)
        assert optimiser.weight_decay == 0.0

    def test_accepts_custom_weight_decay(self):
        optimiser = AdamW(quadratic, weight_decay=0.1)
        assert optimiser.weight_decay == pytest.approx(0.1)

    @pytest.mark.parametrize(
        "weight_decay",
        [-0.1, np.nan, np.inf, -np.inf],
    )
    def test_rejects_invalid_weight_decay(self, weight_decay):
        with pytest.raises(ValueError):
            AdamW(quadratic, weight_decay=weight_decay)

    def test_accepts_adam_parameters(self):
        optimiser = AdamW(
            quadratic,
            beta1=0.8,
            beta2=0.99,
            epsilon=1e-6,
            weight_decay=0.02,
        )

        assert optimiser.beta1 == 0.8
        assert optimiser.beta2 == 0.99
        assert optimiser.epsilon == pytest.approx(1e-6)
        assert optimiser.weight_decay == pytest.approx(0.02)

    def test_returns_valid_result(self):
        result = AdamW(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 2.0]))

        assert_valid_result(result)


# ============================================================
# BFGS
# ============================================================


class TestBFGS:

    def make_optimiser(self, **kwargs):
        return BFGS(
            quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
            **kwargs,
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert result.fun < 1e-6
        np.testing.assert_allclose(result.x, [0.0, 0.0], atol=1e-3)

    def test_minimises_shifted_quadratic(self):
        result = BFGS(
            shifted_quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
        ).minimise(np.array([0.0, 0.0]))

        assert result.fun < 1e-6
        np.testing.assert_allclose(result.x, [2.0, 2.0], atol=1e-3)

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0])
        )

        assert_valid_result(result)

    def test_accepts_disabled_line_search(self):
        result = BFGS(
            quadratic,
            line_search=False,
            config=make_config(
                learning_rate=0.1,
                max_iterations=100,
            ),
        ).minimise(np.array([1.0, 1.0]))

        assert_valid_result(result)

    def test_rejects_invalid_line_search_setting(self):
        with pytest.raises(ValueError):
            BFGS(quadratic, line_search="yes")


# ============================================================
# L-BFGS
# ============================================================


class TestLBFGS:

    def make_optimiser(self, **kwargs):
        return LBFGS(
            quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
            **kwargs,
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert result.fun < 1e-6
        np.testing.assert_allclose(result.x, [0.0, 0.0], atol=1e-3)

    def test_minimises_shifted_quadratic(self):
        result = LBFGS(
            shifted_quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
        ).minimise(np.array([0.0, 0.0]))

        assert result.fun < 1e-6
        np.testing.assert_allclose(result.x, [2.0, 2.0], atol=1e-3)

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0])
        )

        assert_valid_result(result)

    def test_respects_memory_limit(self):
        result = self.make_optimiser(memory=2).minimise(
            np.array([1.0, 2.0])
        )

        assert result.metadata["memory_used"] <= 2

    @pytest.mark.parametrize("memory", [0, -1, 1.5, True])
    def test_rejects_invalid_memory(self, memory):
        with pytest.raises(ValueError):
            LBFGS(quadratic, memory=memory)


# ============================================================
# Conjugate Gradient
# ============================================================


class TestConjugateGradient:

    def test_minimises_quadratic(self):
        optimiser = ConjugateGradient(
            quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
        )

        result = optimiser.minimise(np.array([2.0, -3.0]))

        assert result.fun < 1e-5
        np.testing.assert_allclose(result.x, [0.0, 0.0], atol=1e-2)

    def test_minimises_shifted_quadratic(self):
        optimiser = ConjugateGradient(
            shifted_quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.fun < 1e-5

    def test_returns_valid_result(self):
        result = ConjugateGradient(
            quadratic,
            config=make_config(learning_rate=1.0),
        ).minimise(np.array([1.0, 2.0]))

        assert_valid_result(result)


# ============================================================
# Newton's Method
# ============================================================


class TestNewtonMethod:

    def make_optimiser(self):
        return NewtonMethod(
            quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=100,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert result.fun < 1e-6
        np.testing.assert_allclose(result.x, [0.0, 0.0], atol=1e-3)

    def test_minimises_shifted_quadratic(self):
        result = NewtonMethod(
            shifted_quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=100,
            ),
        ).minimise(np.array([0.0, 0.0]))

        assert result.fun < 1e-6
        np.testing.assert_allclose(result.x, [2.0, 2.0], atol=1e-3)

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0])
        )

        assert_valid_result(result)

    def test_rejects_invalid_hessian_epsilon(self):
        with pytest.raises(ValueError):
            NewtonMethod(quadratic, hessian_epsilon=0.0)

    def test_rejects_negative_regularisation(self):
        with pytest.raises(ValueError):
            NewtonMethod(quadratic, regularisation=-1.0)


# ============================================================
# Coordinate Descent
# ============================================================


class TestCoordinateDescent:

    def make_optimiser(self):
        return CoordinateDescent(
            quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert result.fun < 1e-5
        np.testing.assert_allclose(result.x, [0.0, 0.0], atol=1e-2)

    def test_minimises_shifted_quadratic(self):
        result = CoordinateDescent(
            shifted_quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
        ).minimise(np.array([0.0, 0.0]))

        assert result.fun < 1e-5
        np.testing.assert_allclose(result.x, [2.0, 2.0], atol=1e-2)

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0])
        )

        assert_valid_result(result)

    def test_rejects_invalid_initial_point(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(np.array([np.nan]))


# ============================================================
# Cross-algorithm consistency
# ============================================================


class TestGradientOptimiserConsistency:

    @pytest.mark.parametrize(
        "optimiser_class,kwargs",
        [
            (GradientDescent, {}),
            (Momentum, {"momentum": 0.8}),
            (NesterovAcceleratedGradient, {"momentum": 0.8}),
            (Adagrad, {}),
            (RMSProp, {"decay_rate": 0.9}),
            (Adam, {}),
            (AdamW, {"weight_decay": 0.01}),
        ],
    )
    def test_first_order_optimisers_reduce_objective(
        self,
        optimiser_class,
        kwargs,
    ):
        optimiser = optimiser_class(
            quadratic,
            config=make_config(
                learning_rate=0.05,
                max_iterations=500,
            ),
            **kwargs,
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert_valid_result(result)
        assert result.fun < 2.0

    @pytest.mark.parametrize(
        "optimiser_class",
        [
            BFGS,
            LBFGS,
            ConjugateGradient,
            NewtonMethod,
            CoordinateDescent,
        ],
    )
    def test_second_order_and_coordinate_methods_reduce_objective(
        self,
        optimiser_class,
    ):
        optimiser = optimiser_class(
            quadratic,
            config=make_config(
                learning_rate=1.0,
                max_iterations=200,
            ),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert_valid_result(result)
        assert result.fun < 1e-4

    def test_stochastic_optimiser_reduces_objective(self):
        optimiser = StochasticGradientDescent(
            quadratic,
            sample_count=10,
            gradient_function=stochastic_gradient,
            config=make_config(learning_rate=0.05),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 2.0

    def test_minibatch_optimiser_reduces_objective(self):
        optimiser = MiniBatchGradientDescent(
            quadratic,
            sample_count=10,
            batch_size=4,
            gradient_function=minibatch_gradient,
            config=make_config(learning_rate=0.05),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 2.0
