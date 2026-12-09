import numpy as np
import pytest

from montecarlo.optimisation.base import OptimisationConfig
from montecarlo.optimisation.gradient_based import (
    Adam,
    AdamW,
    Adagrad,
    GradientDescent,
    MiniBatchGradientDescent,
    Momentum,
    NesterovAcceleratedGradient,
    RMSProp,
    StochasticGradientDescent,
    numerical_gradient,
)


def quadratic(x):
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def quadratic_gradient(x):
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


def stochastic_gradient(x, sample_index):
    return 2.0 * np.asarray(x, dtype=float)


def minibatch_gradient(x, batch_indices):
    return 2.0 * np.asarray(x, dtype=float)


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
        def objective(x):
            return float(3.0 * x[0] + 4.0 * x[1])

        gradient = numerical_gradient(
            objective,
            np.array([1.0, 2.0]),
        )

        np.testing.assert_allclose(
            gradient,
            [3.0, 4.0],
            atol=1e-6,
        )

    def test_calculates_gradient_for_single_variable(self):
        gradient = numerical_gradient(
            lambda x: float(x[0] ** 2),
            np.array([3.0]),
        )

        np.testing.assert_allclose(
            gradient,
            [6.0],
            atol=1e-5,
        )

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
        gradient = numerical_gradient(
            quadratic,
            np.array([1.0, 2.0]),
        )

        assert isinstance(gradient, np.ndarray)

    def test_does_not_modify_input(self):
        x = np.array([1.0, 2.0])
        original = x.copy()

        numerical_gradient(quadratic, x)

        np.testing.assert_array_equal(x, original)

    def test_rejects_multidimensional_input(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0]])

        with pytest.raises(ValueError, match="1D array"):
            numerical_gradient(quadratic, x)

    @pytest.mark.parametrize(
        "x",
        [
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
        ],
    )
    def test_rejects_non_finite_input(self, x):
        with pytest.raises(ValueError, match="finite values"):
            numerical_gradient(quadratic, x)

    @pytest.mark.parametrize(
        "epsilon",
        [
            0.0,
            -1.0,
            np.nan,
            np.inf,
            -np.inf,
        ],
    )
    def test_rejects_invalid_epsilon(self, epsilon):
        with pytest.raises(ValueError, match="positive and finite"):
            numerical_gradient(
                quadratic,
                np.array([1.0]),
                epsilon=epsilon,
            )

    def test_rejects_non_finite_gradient(self):
        def objective(x):
            return float("nan")

        with pytest.raises(ValueError, match="non-finite"):
            numerical_gradient(
                objective,
                np.array([1.0]),
            )

    def test_handles_empty_vector(self):
        gradient = numerical_gradient(
            quadratic,
            np.array([], dtype=float),
        )

        assert isinstance(gradient, np.ndarray)
        assert gradient.shape == (0,)


class TestGradientDescent:
    def test_minimises_quadratic_function(self):
        optimiser = GradientDescent(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(
            np.array([2.0, -3.0]),
        )

        assert result.fun < 1e-5
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_returns_optimisation_result(self):
        optimiser = GradientDescent(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert result.x is not None
        assert isinstance(result.fun, float)
        assert isinstance(result.iterations, int)
        assert isinstance(result.converged, bool)
        assert isinstance(result.message, str)
        assert isinstance(result.history, list)

    def test_history_contains_objective_values(self):
        optimiser = GradientDescent(
            quadratic,
            config=make_config(max_iterations=10),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert len(result.history) >= 1
        assert all(np.isfinite(value) for value in result.history)

    def test_history_generally_decreases(self):
        optimiser = GradientDescent(
            quadratic,
            config=make_config(max_iterations=20),
        )

        result = optimiser.minimise(np.array([2.0, 2.0]))

        assert result.history[-1] < result.history[0]

    def test_detects_gradient_convergence_at_minimum(self):
        optimiser = GradientDescent(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.converged is True
        assert result.iterations == 0

    def test_stops_at_maximum_iterations(self):
        optimiser = GradientDescent(
            quadratic,
            config=make_config(
                learning_rate=0.001,
                max_iterations=2,
                tolerance=1e-15,
            ),
        )

        result = optimiser.minimise(np.array([10.0, 10.0]))

        assert result.converged is False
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
        optimiser = GradientDescent(
            quadratic,
            config=make_config(),
        )

        with pytest.raises(ValueError, match="finite 1D array"):
            optimiser.minimise(x0)

    def test_does_not_modify_initial_point(self):
        x0 = np.array([2.0, 3.0])
        original = x0.copy()

        optimiser = GradientDescent(
            quadratic,
            config=make_config(),
        )

        optimiser.minimise(x0)

        np.testing.assert_array_equal(x0, original)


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

    def test_minimises_quadratic_function(self):
        optimiser = self.make_optimiser()

        result = optimiser.minimise(
            np.array([1.0, 1.0]),
        )

        assert result.fun < 1e-5
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_returns_optimisation_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0]),
        )

        assert isinstance(result.fun, float)
        assert isinstance(result.iterations, int)
        assert isinstance(result.converged, bool)
        assert isinstance(result.history, list)

    def test_records_objective_history(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0]),
        )

        assert len(result.history) >= 1
        assert all(np.isfinite(value) for value in result.history)

    def test_uses_sample_indices(self):
        received_indices = []

        def gradient(x, sample_index):
            received_indices.append(sample_index)
            return 2.0 * x

        optimiser = self.make_optimiser(
            gradient_function=gradient,
        )

        optimiser.minimise(np.array([1.0]))

        assert len(received_indices) >= 1
        assert all(
            0 <= index < optimiser.sample_count
            for index in received_indices
        )

    def test_reproducible_with_same_seed(self):
        config = make_config(seed=123)

        first = self.make_optimiser(config=config).minimise(
            np.array([1.0, 2.0]),
        )

        second = self.make_optimiser(config=config).minimise(
            np.array([1.0, 2.0]),
        )

        np.testing.assert_allclose(first.x, second.x)
        assert first.history == pytest.approx(second.history)

    def test_rejects_invalid_sample_count(self):
        for sample_count in [0, -1, 1.5, True]:
            with pytest.raises(ValueError, match="positive integer"):
                self.make_optimiser(sample_count=sample_count)

    def test_rejects_non_callable_gradient(self):
        with pytest.raises(TypeError, match="callable"):
            self.make_optimiser(gradient_function=None)

    def test_rejects_gradient_with_wrong_shape(self):
        def invalid_gradient(x, sample_index):
            return np.array([1.0, 2.0])

        optimiser = self.make_optimiser(
            gradient_function=invalid_gradient,
        )

        with pytest.raises(ValueError, match="match x shape"):
            optimiser.minimise(np.array([1.0]))

    def test_rejects_non_finite_gradient(self):
        def invalid_gradient(x, sample_index):
            return np.array([np.nan])

        optimiser = self.make_optimiser(
            gradient_function=invalid_gradient,
        )

        with pytest.raises(ValueError, match="finite"):
            optimiser.minimise(np.array([1.0]))

    @pytest.mark.parametrize(
        "x0",
        [
            np.array([[1.0, 2.0]]),
            np.array([np.nan]),
            np.array([np.inf]),
        ],
    )
    def test_rejects_invalid_initial_point(self, x0):
        with pytest.raises(ValueError, match="finite 1D array"):
            self.make_optimiser().minimise(x0)

    def test_stops_at_maximum_iterations(self):
        optimiser = self.make_optimiser(
            gradient_function=lambda x, index: np.ones_like(x),
            config=make_config(
                learning_rate=0.1,
                max_iterations=3,
                tolerance=1e-12,
            ),
        )

        result = optimiser.minimise(np.array([10.0]))

        assert result.iterations == 3
        assert result.converged is False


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

    def test_minimises_quadratic_function(self):
        optimiser = self.make_optimiser()

        result = optimiser.minimise(
            np.array([1.0, 1.0]),
        )

        assert result.fun < 1e-5
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_returns_optimisation_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0]),
        )

        assert isinstance(result.fun, float)
        assert isinstance(result.iterations, int)
        assert isinstance(result.converged, bool)
        assert isinstance(result.history, list)

    def test_records_objective_history(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 2.0]),
        )

        assert len(result.history) >= 1
        assert all(np.isfinite(value) for value in result.history)

    def test_passes_batch_indices_to_gradient(self):
        received_batches = []

        def gradient(x, batch_indices):
            received_batches.append(batch_indices.copy())
            return 2.0 * x

        optimiser = self.make_optimiser(
            gradient_function=gradient,
        )

        optimiser.minimise(np.array([1.0]))

        assert len(received_batches) >= 1

        for indices in received_batches:
            assert len(indices) == optimiser.batch_size
            assert len(np.unique(indices)) == optimiser.batch_size
            assert np.all(indices >= 0)
            assert np.all(indices < optimiser.sample_count)

    def test_reproducible_with_same_seed(self):
        config = make_config(seed=123)

        first = self.make_optimiser(config=config).minimise(
            np.array([1.0, 2.0]),
        )

        second = self.make_optimiser(config=config).minimise(
            np.array([1.0, 2.0]),
        )

        np.testing.assert_allclose(first.x, second.x)
        assert first.history == pytest.approx(second.history)

    def test_rejects_zero_sample_count(self):
        with pytest.raises(ValueError, match="sample_count must be positive"):
            self.make_optimiser(sample_count=0)

    def test_rejects_invalid_batch_size(self):
        for batch_size in [0, -1, 11]:
            with pytest.raises(ValueError, match="batch_size"):
                self.make_optimiser(batch_size=batch_size)

    def test_rejects_non_callable_gradient(self):
        with pytest.raises(TypeError, match="callable"):
            self.make_optimiser(gradient_function=None)

    def test_rejects_gradient_with_wrong_shape(self):
        def invalid_gradient(x, indices):
            return np.array([1.0, 2.0])

        optimiser = self.make_optimiser(
            gradient_function=invalid_gradient,
        )

        with pytest.raises(ValueError, match="match x shape"):
            optimiser.minimise(np.array([1.0]))

    def test_rejects_non_finite_gradient(self):
        def invalid_gradient(x, indices):
            return np.array([np.inf])

        optimiser = self.make_optimiser(
            gradient_function=invalid_gradient,
        )

        with pytest.raises(ValueError, match="finite"):
            optimiser.minimise(np.array([1.0]))

    @pytest.mark.parametrize(
        "x0",
        [
            np.array([[1.0, 2.0]]),
            np.array([np.nan]),
            np.array([np.inf]),
        ],
    )
    def test_rejects_invalid_initial_point(self, x0):
        with pytest.raises(ValueError, match="finite 1D array"):
            self.make_optimiser().minimise(x0)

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
        assert result.converged is False


class TestMomentum:
    def test_minimises_quadratic_function(self):
        optimiser = Momentum(
            quadratic,
            momentum=0.8,
            config=make_config(learning_rate=0.05),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_accepts_zero_momentum(self):
        optimiser = Momentum(
            quadratic,
            momentum=0.0,
            config=make_config(),
        )

        assert optimiser.momentum == 0.0

    def test_accepts_momentum_close_to_one(self):
        optimiser = Momentum(
            quadratic,
            momentum=0.999,
            config=make_config(),
        )

        assert optimiser.momentum == pytest.approx(0.999)

    @pytest.mark.parametrize(
        "momentum",
        [-0.1, 1.0, 1.5],
    )
    def test_rejects_invalid_momentum(self, momentum):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            Momentum(quadratic, momentum=momentum)

    def test_returns_optimisation_result(self):
        optimiser = Momentum(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result.history, list)
        assert isinstance(result.fun, float)
        assert isinstance(result.converged, bool)

    def test_rejects_invalid_initial_point(self):
        optimiser = Momentum(
            quadratic,
            config=make_config(),
        )

        with pytest.raises(ValueError, match="finite 1D array"):
            optimiser.minimise(np.array([np.nan]))


class TestNesterovAcceleratedGradient:
    def test_minimises_quadratic_function(self):
        optimiser = NesterovAcceleratedGradient(
            quadratic,
            momentum=0.8,
            config=make_config(learning_rate=0.05),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_returns_optimisation_result(self):
        optimiser = NesterovAcceleratedGradient(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result.history, list)
        assert isinstance(result.fun, float)
        assert isinstance(result.converged, bool)

    def test_history_contains_finite_values(self):
        optimiser = NesterovAcceleratedGradient(
            quadratic,
            config=make_config(max_iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert all(np.isfinite(value) for value in result.history)

    def test_rejects_invalid_initial_point(self):
        optimiser = NesterovAcceleratedGradient(
            quadratic,
            config=make_config(),
        )

        with pytest.raises(ValueError, match="finite 1D array"):
            optimiser.minimise(np.array([np.inf]))


class TestAdagrad:
    def test_minimises_quadratic_function(self):
        optimiser = Adagrad(
            quadratic,
            config=make_config(learning_rate=0.5),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_returns_optimisation_result(self):
        optimiser = Adagrad(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result.history, list)
        assert isinstance(result.fun, float)
        assert isinstance(result.converged, bool)

    def test_history_contains_finite_values(self):
        optimiser = Adagrad(
            quadratic,
            config=make_config(max_iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert all(np.isfinite(value) for value in result.history)

    def test_rejects_invalid_initial_point(self):
        optimiser = Adagrad(
            quadratic,
            config=make_config(),
        )

        with pytest.raises(ValueError, match="finite 1D array"):
            optimiser.minimise(np.array([np.nan]))


class TestRMSProp:
    def test_minimises_quadratic_function(self):
        optimiser = RMSProp(
            quadratic,
            decay_rate=0.9,
            config=make_config(learning_rate=0.1),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_accepts_zero_decay_rate(self):
        optimiser = RMSProp(
            quadratic,
            decay_rate=0.0,
        )

        assert optimiser.decay_rate == 0.0

    def test_accepts_decay_rate_close_to_one(self):
        optimiser = RMSProp(
            quadratic,
            decay_rate=0.999,
        )

        assert optimiser.decay_rate == pytest.approx(0.999)

    @pytest.mark.parametrize(
        "decay_rate",
        [-0.1, 1.0, 1.5],
    )
    def test_rejects_invalid_decay_rate(self, decay_rate):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            RMSProp(quadratic, decay_rate=decay_rate)

    def test_returns_optimisation_result(self):
        optimiser = RMSProp(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result.history, list)
        assert isinstance(result.fun, float)
        assert isinstance(result.converged, bool)

    def test_rejects_invalid_initial_point(self):
        optimiser = RMSProp(
            quadratic,
            config=make_config(),
        )

        with pytest.raises(ValueError, match="finite 1D array"):
            optimiser.minimise(np.array([np.inf]))


class TestAdam:
    def test_minimises_quadratic_function(self):
        optimiser = Adam(
            quadratic,
            config=make_config(learning_rate=0.1),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_accepts_custom_beta_values(self):
        optimiser = Adam(
            quadratic,
            beta1=0.8,
            beta2=0.99,
        )

        assert optimiser.beta1 == 0.8
        assert optimiser.beta2 == 0.99

    @pytest.mark.parametrize(
        "beta1",
        [-0.1, 1.0, 1.5],
    )
    def test_rejects_invalid_beta1(self, beta1):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            Adam(quadratic, beta1=beta1)

    @pytest.mark.parametrize(
        "beta2",
        [-0.1, 1.0, 1.5],
    )
    def test_rejects_invalid_beta2(self, beta2):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            Adam(quadratic, beta2=beta2)

    @pytest.mark.parametrize(
        "epsilon",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_rejects_invalid_epsilon(self, epsilon):
        with pytest.raises(ValueError, match="positive and finite"):
            Adam(quadratic, epsilon=epsilon)

    def test_accepts_custom_epsilon(self):
        optimiser = Adam(
            quadratic,
            epsilon=1e-6,
        )

        assert optimiser.epsilon == pytest.approx(1e-6)

    def test_returns_optimisation_result(self):
        optimiser = Adam(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result.history, list)
        assert isinstance(result.fun, float)
        assert isinstance(result.converged, bool)

    def test_history_contains_finite_values(self):
        optimiser = Adam(
            quadratic,
            config=make_config(max_iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert all(np.isfinite(value) for value in result.history)

    def test_detects_convergence_at_minimum(self):
        optimiser = Adam(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.converged is True
        assert result.iterations == 0

    def test_rejects_invalid_initial_point(self):
        optimiser = Adam(
            quadratic,
            config=make_config(),
        )

        with pytest.raises(ValueError, match="finite 1D array"):
            optimiser.minimise(np.array([np.nan]))


class TestAdamW:
    def test_minimises_quadratic_function(self):
        optimiser = AdamW(
            quadratic,
            weight_decay=0.01,
            config=make_config(learning_rate=0.1),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert result.fun < 1e-4
        np.testing.assert_allclose(
            result.x,
            [0.0, 0.0],
            atol=1e-2,
        )

    def test_accepts_zero_weight_decay(self):
        optimiser = AdamW(
            quadratic,
            weight_decay=0.0,
        )

        assert optimiser.weight_decay == 0.0

    def test_accepts_custom_weight_decay(self):
        optimiser = AdamW(
            quadratic,
            weight_decay=0.1,
        )

        assert optimiser.weight_decay == pytest.approx(0.1)

    @pytest.mark.parametrize(
        "weight_decay",
        [-0.1, np.nan, np.inf, -np.inf],
    )
    def test_rejects_invalid_weight_decay(self, weight_decay):
        with pytest.raises(ValueError, match="non-negative and finite"):
            AdamW(
                quadratic,
                weight_decay=weight_decay,
            )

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

    def test_returns_optimisation_result(self):
        optimiser = AdamW(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result.history, list)
        assert isinstance(result.fun, float)
        assert isinstance(result.converged, bool)

    def test_history_contains_finite_values(self):
        optimiser = AdamW(
            quadratic,
            config=make_config(max_iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert all(np.isfinite(value) for value in result.history)

    def test_detects_convergence_at_minimum(self):
        optimiser = AdamW(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.converged is True
        assert result.iterations == 0

    def test_rejects_invalid_initial_point(self):
        optimiser = AdamW(
            quadratic,
            config=make_config(),
        )

        with pytest.raises(ValueError, match="finite 1D array"):
            optimiser.minimise(np.array([np.inf]))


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
    def test_gradient_optimisers_reduce_objective(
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

        result = optimiser.minimise(
            np.array([1.0, -1.0]),
        )

        assert result.fun < 2.0
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)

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