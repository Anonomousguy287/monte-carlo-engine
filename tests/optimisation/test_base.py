
"""
Tests for shared optimisation foundations.

Run with:
    pytest tests/optimisation/test_base.py -v
"""

from abc import ABC
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from montecarlo.optimisation.base import (
    Array,
    ObjectiveFunction,
    evaluate_objective,
    OptimisationConfig,
    ConvergenceCriteria,
    OptimisationResult,
    Optimiser,
)


# Type aliases

class TestTypeAliases:

    def test_array_alias_accepts_numpy_array(self):
        x: Array = np.array([1.0, 2.0, 3.0])
        assert isinstance(x, np.ndarray)

    def test_objective_function_alias_accepts_callable(self):
        def objective(x):
            return float(np.sum(x**2))

        func: ObjectiveFunction = objective
        assert callable(func)


# Objective function evaluation

class TestEvaluateObjective:

    def test_evaluates_simple_quadratic(self):
        objective = lambda x: np.sum(x**2)
        x = np.array([3.0, 4.0])

        result = evaluate_objective(objective, x)

        assert result == pytest.approx(25.0)
        assert isinstance(result, float)

    def test_evaluates_objective_at_minimum(self):
        objective = lambda x: np.sum((x - 2.0)**2)
        x = np.array([2.0, 2.0])

        assert evaluate_objective(objective, x) == pytest.approx(0.0)

    def test_accepts_list_as_input(self):
        objective = lambda x: np.sum(x**2)

        result = evaluate_objective(objective, [3, 4])

        assert result == pytest.approx(25.0)

    def test_converts_input_to_float_array(self):
        received = {}

        def objective(x):
            received["x"] = x
            return np.sum(x**2)

        evaluate_objective(objective, [1, 2, 3])

        assert isinstance(received["x"], np.ndarray)
        assert received["x"].dtype == np.float64

    def test_passes_one_dimensional_array_to_objective(self):
        received = {}

        def objective(x):
            received["shape"] = x.shape
            return np.sum(x**2)

        evaluate_objective(objective, np.array([1.0, 2.0]))

        assert received["shape"] == (2,)

    def test_accepts_integer_scalar_return(self):
        result = evaluate_objective(lambda x: 5, np.array([1.0]))

        assert result == 5.0
        assert isinstance(result, float)

    def test_accepts_numpy_scalar_return(self):
        result = evaluate_objective(
            lambda x: np.float64(3.5),
            np.array([1.0]),
        )

        assert result == pytest.approx(3.5)

    def test_accepts_negative_objective_value(self):
        result = evaluate_objective(
            lambda x: -np.sum(x),
            np.array([2.0, 3.0]),
        )

        assert result == pytest.approx(-5.0)

    @pytest.mark.parametrize(
        "x",
        [
            np.array([[1.0, 2.0]]),
            np.array([[1.0], [2.0]]),
            np.array([[[1.0]]]),
        ],
    )
    def test_rejects_non_one_dimensional_input(self, x):
        with pytest.raises(ValueError, match="1D array"):
            evaluate_objective(lambda z: np.sum(z), x)

    def test_rejects_scalar_input(self):
        with pytest.raises(ValueError, match="1D array"):
            evaluate_objective(lambda x: x, 5.0)

    @pytest.mark.parametrize(
        "return_value",
        [
            [1.0, 2.0],
            (1.0, 2.0),
            np.array([1.0, 2.0]),
            {"value": 1.0},
        ],
    )
    def test_rejects_non_scalar_objective_return(self, return_value):
        with pytest.raises(ValueError, match="scalar"):
            evaluate_objective(
                lambda x: return_value,
                np.array([1.0]),
            )

    @pytest.mark.parametrize(
        "return_value",
        [
            np.nan,
            np.inf,
            -np.inf,
        ],
    )
    def test_rejects_non_finite_objective_return(self, return_value):
        with pytest.raises(ValueError, match="non-finite"):
            evaluate_objective(
                lambda x: return_value,
                np.array([1.0]),
            )

    def test_propagates_objective_exception(self):
        def objective(x):
            raise RuntimeError("Objective evaluation failed")

        with pytest.raises(RuntimeError, match="Objective evaluation failed"):
            evaluate_objective(objective, np.array([1.0]))

    def test_does_not_modify_input_array(self):
        x = np.array([1.0, 2.0, 3.0])
        original = x.copy()

        evaluate_objective(lambda z: np.sum(z**2), x)

        np.testing.assert_array_equal(x, original)


# Optimisation configuration

class TestOptimisationConfig:

    def test_default_configuration(self):
        config = OptimisationConfig()

        assert config.max_iterations == 1000
        assert config.tolerance == pytest.approx(1e-6)
        assert config.learning_rate == pytest.approx(0.01)
        assert config.seed is None

    def test_custom_configuration(self):
        config = OptimisationConfig(
            max_iterations=500,
            tolerance=1e-5,
            learning_rate=0.1,
            seed=42,
        )

        assert config.max_iterations == 500
        assert config.tolerance == pytest.approx(1e-5)
        assert config.learning_rate == pytest.approx(0.1)
        assert config.seed == 42

    @pytest.mark.parametrize(
        "max_iterations",
        [0, -1, -100, 1.5, True],
    )
    def test_rejects_invalid_max_iterations(self, max_iterations):
        with pytest.raises(ValueError, match="max_iterations"):
            OptimisationConfig(max_iterations=max_iterations)

    @pytest.mark.parametrize(
        "tolerance",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_rejects_invalid_tolerance(self, tolerance):
        with pytest.raises(ValueError, match="tolerance"):
            OptimisationConfig(tolerance=tolerance)

    @pytest.mark.parametrize(
        "learning_rate",
        [0.0, -0.1, np.nan, np.inf, -np.inf],
    )
    def test_rejects_invalid_learning_rate(self, learning_rate):
        with pytest.raises(ValueError, match="learning_rate"):
            OptimisationConfig(learning_rate=learning_rate)

    def test_accepts_minimum_valid_max_iterations(self):
        config = OptimisationConfig(max_iterations=1)

        assert config.max_iterations == 1

    def test_accepts_small_positive_tolerance(self):
        config = OptimisationConfig(tolerance=1e-12)

        assert config.tolerance == pytest.approx(1e-12)

    def test_accepts_small_positive_learning_rate(self):
        config = OptimisationConfig(learning_rate=1e-12)

        assert config.learning_rate == pytest.approx(1e-12)

    def test_seed_is_preserved(self):
        config = OptimisationConfig(seed=123)

        assert config.seed == 123

    def test_seed_can_be_none(self):
        config = OptimisationConfig(seed=None)

        assert config.seed is None


# Convergence criteria

class TestConvergenceCriteria:

    def test_default_criteria(self):
        criteria = ConvergenceCriteria()

        assert criteria.tolerance == pytest.approx(1e-6)
        assert criteria.patience == 10

    def test_custom_criteria(self):
        criteria = ConvergenceCriteria(
            tolerance=1e-4,
            patience=20,
        )

        assert criteria.tolerance == pytest.approx(1e-4)
        assert criteria.patience == 20

    @pytest.mark.parametrize(
        "tolerance",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_rejects_invalid_tolerance(self, tolerance):
        with pytest.raises(ValueError, match="tolerance"):
            ConvergenceCriteria(tolerance=tolerance)

    @pytest.mark.parametrize(
        "patience",
        [0, -1, -10, 1.5, True],
    )
    def test_rejects_invalid_patience(self, patience):
        with pytest.raises(ValueError, match="patience"):
            ConvergenceCriteria(patience=patience)

    def test_accepts_minimum_valid_patience(self):
        criteria = ConvergenceCriteria(patience=1)

        assert criteria.patience == 1

    def test_detects_convergence_with_identical_values(self):
        criteria = ConvergenceCriteria(tolerance=1e-6)

        assert criteria.has_converged(10.0, 10.0)

    def test_detects_convergence_within_tolerance(self):
        criteria = ConvergenceCriteria(tolerance=0.01)

        assert criteria.has_converged(10.0, 10.005)

    def test_detects_convergence_at_tolerance_boundary(self):
        criteria = ConvergenceCriteria(tolerance=0.1)

        assert criteria.has_converged(0.0, 0.1)

    def test_does_not_detect_convergence_outside_tolerance(self):
        criteria = ConvergenceCriteria(tolerance=0.01)

        assert not criteria.has_converged(10.0, 10.02)

    def test_convergence_check_is_symmetric(self):
        criteria = ConvergenceCriteria(tolerance=0.1)

        assert criteria.has_converged(1.0, 1.05)
        assert criteria.has_converged(1.05, 1.0)

    def test_detects_convergence_for_negative_values(self):
        criteria = ConvergenceCriteria(tolerance=0.01)

        assert criteria.has_converged(-10.0, -10.005)

    def test_detects_convergence_for_zero_values(self):
        criteria = ConvergenceCriteria(tolerance=1e-6)

        assert criteria.has_converged(0.0, 0.0)


# Optimisation results

class TestOptimisationResult:

    def test_creates_valid_result(self):
        result = OptimisationResult(
            x=np.array([1.0, 2.0]),
            fun=3.5,
            iterations=100,
            converged=True,
        )

        np.testing.assert_array_equal(result.x, [1.0, 2.0])
        assert result.fun == pytest.approx(3.5)
        assert result.iterations == 100
        assert result.converged is True

    def test_default_message(self):
        result = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=10,
            converged=True,
        )

        assert result.message == ""

    def test_default_history_is_empty(self):
        result = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=10,
            converged=True,
        )

        assert result.history == []

    def test_default_metadata_is_empty(self):
        result = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=10,
            converged=True,
        )

        assert result.metadata == {}

    def test_accepts_custom_message(self):
        result = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=10,
            converged=True,
            message="Converged successfully",
        )

        assert result.message == "Converged successfully"

    def test_accepts_custom_history(self):
        history = [10.0, 5.0, 2.0, 1.0]

        result = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=3,
            converged=True,
            history=history,
        )

        assert result.history == history

    def test_accepts_custom_metadata(self):
        metadata = {
            "algorithm": "gradient_descent",
            "evaluations": 50,
        }

        result = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=10,
            converged=True,
            metadata=metadata,
        )

        assert result.metadata == metadata

    def test_converts_list_to_numpy_array(self):
        result = OptimisationResult(
            x=[1, 2, 3],
            fun=5.0,
            iterations=10,
            converged=True,
        )

        assert isinstance(result.x, np.ndarray)
        assert result.x.dtype == np.float64
        np.testing.assert_array_equal(result.x, [1.0, 2.0, 3.0])

    def test_copies_input_array(self):
        x = np.array([1.0, 2.0])
        result = OptimisationResult(
            x=x,
            fun=5.0,
            iterations=10,
            converged=True,
        )

        x[0] = 99.0

        np.testing.assert_array_equal(result.x, [1.0, 2.0])

    def test_converts_objective_value_to_float(self):
        result = OptimisationResult(
            x=np.array([1.0]),
            fun=5,
            iterations=10,
            converged=True,
        )

        assert result.fun == 5.0
        assert isinstance(result.fun, float)

    def test_accepts_zero_iterations(self):
        result = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=0,
            converged=False,
        )

        assert result.iterations == 0

    def test_accepts_negative_objective_value(self):
        result = OptimisationResult(
            x=np.array([1.0]),
            fun=-10.0,
            iterations=10,
            converged=True,
        )

        assert result.fun == pytest.approx(-10.0)

    @pytest.mark.parametrize(
        "x",
        [
            np.array([[1.0, 2.0]]),
            np.array([[1.0], [2.0]]),
            np.array([[[1.0]]]),
        ],
    )
    def test_rejects_non_one_dimensional_parameters(self, x):
        with pytest.raises(ValueError, match="1D array"):
            OptimisationResult(
                x=x,
                fun=1.0,
                iterations=10,
                converged=True,
            )

    def test_rejects_scalar_parameters(self):
        with pytest.raises(ValueError, match="1D array"):
            OptimisationResult(
                x=1.0,
                fun=1.0,
                iterations=10,
                converged=True,
            )

    @pytest.mark.parametrize(
        "x",
        [
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
            np.array([1.0, np.nan]),
        ],
    )
    def test_rejects_non_finite_parameters(self, x):
        with pytest.raises(ValueError, match="finite"):
            OptimisationResult(
                x=x,
                fun=1.0,
                iterations=10,
                converged=True,
            )

    @pytest.mark.parametrize(
        "fun",
        [np.nan, np.inf, -np.inf],
    )
    def test_rejects_non_finite_objective_result(self, fun):
        with pytest.raises(ValueError, match="finite"):
            OptimisationResult(
                x=np.array([1.0]),
                fun=fun,
                iterations=10,
                converged=True,
            )

    @pytest.mark.parametrize(
        "iterations",
        [-1, -10, 1.5, True],
    )
    def test_rejects_invalid_iteration_count(self, iterations):
        with pytest.raises(ValueError, match="iterations"):
            OptimisationResult(
                x=np.array([1.0]),
                fun=1.0,
                iterations=iterations,
                converged=True,
            )

    def test_default_history_lists_are_independent(self):
        result_a = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=1,
            converged=True,
        )
        result_b = OptimisationResult(
            x=np.array([2.0]),
            fun=2.0,
            iterations=1,
            converged=True,
        )

        result_a.history.append(10.0)

        assert result_a.history == [10.0]
        assert result_b.history == []

    def test_default_metadata_dictionaries_are_independent(self):
        result_a = OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=1,
            converged=True,
        )
        result_b = OptimisationResult(
            x=np.array([2.0]),
            fun=2.0,
            iterations=1,
            converged=True,
        )

        result_a.metadata["algorithm"] = "test"

        assert result_a.metadata == {"algorithm": "test"}
        assert result_b.metadata == {}


# Optimiser abstract base class

class TestOptimiser:

    def test_optimiser_is_abstract(self):
        assert issubclass(Optimiser, ABC)

        with pytest.raises(TypeError):
            Optimiser(lambda x: np.sum(x**2))

    def test_rejects_non_callable_objective(self):
        with pytest.raises(TypeError, match="callable"):
            _ConcreteOptimiser(objective=123)

    def test_creates_default_configuration(self):
        optimiser = _ConcreteOptimiser(
            objective=lambda x: np.sum(x**2),
        )

        assert isinstance(optimiser.config, OptimisationConfig)
        assert optimiser.config.max_iterations == 1000
        assert optimiser.config.tolerance == pytest.approx(1e-6)

    def test_accepts_custom_configuration(self):
        config = OptimisationConfig(
            max_iterations=200,
            tolerance=1e-5,
            learning_rate=0.05,
            seed=42,
        )

        optimiser = _ConcreteOptimiser(
            objective=lambda x: np.sum(x**2),
            config=config,
        )

        assert optimiser.config is config

    def test_stores_objective_function(self):
        objective = lambda x: np.sum(x**2)

        optimiser = _ConcreteOptimiser(objective=objective)

        assert optimiser.objective is objective

    def test_evaluate_uses_configured_objective(self):
        objective = lambda x: np.sum(x**2)

        optimiser = _ConcreteOptimiser(objective=objective)

        result = optimiser.evaluate(np.array([3.0, 4.0]))

        assert result == pytest.approx(25.0)

    def test_evaluate_accepts_list_input(self):
        optimiser = _ConcreteOptimiser(
            objective=lambda x: np.sum(x**2),
        )

        result = optimiser.evaluate([3, 4])

        assert result == pytest.approx(25.0)

    def test_evaluate_rejects_invalid_input(self):
        optimiser = _ConcreteOptimiser(
            objective=lambda x: np.sum(x**2),
        )

        with pytest.raises(ValueError, match="1D array"):
            optimiser.evaluate(np.array([[1.0, 2.0]]))

    def test_evaluate_rejects_non_finite_objective_result(self):
        optimiser = _ConcreteOptimiser(
            objective=lambda x: np.nan,
        )

        with pytest.raises(ValueError, match="non-finite"):
            optimiser.evaluate(np.array([1.0]))

    def test_minimise_can_be_implemented_by_subclass(self):
        optimiser = _ConcreteOptimiser(
            objective=lambda x: np.sum(x**2),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result, OptimisationResult)
        np.testing.assert_array_equal(result.x, [0.0, 0.0])
        assert result.fun == pytest.approx(0.0)
        assert result.converged is True

    def test_subclass_minimise_uses_evaluate(self):
        calls = []

        def objective(x):
            calls.append(x.copy())
            return np.sum(x**2)

        optimiser = _ConcreteOptimiser(objective=objective)

        optimiser.minimise(np.array([1.0, 2.0]))

        assert len(calls) == 1
        np.testing.assert_array_equal(calls[0], [0.0, 0.0])


# Concrete optimiser used to test the abstract interface

class _ConcreteOptimiser(Optimiser):

    def minimise(self, x0: Array) -> OptimisationResult:
        """
        Minimal implementation for testing the base interface.

        This is not intended to be a real optimisation algorithm.
        """

        x = np.zeros_like(np.asarray(x0, dtype=float))
        fun = self.evaluate(x)

        return OptimisationResult(
            x=x,
            fun=fun,
            iterations=1,
            converged=True,
            message="Test optimiser completed",
        )

def test_convergence_patience_requires_consecutive_stable_iterations():
    criteria = ConvergenceCriteria(tolerance=0.01, patience=3)

    assert not criteria.update(1.0, 1.001)
    assert not criteria.update(1.0, 1.001)
    assert criteria.update(1.0, 1.001)


def test_convergence_patience_resets_after_unstable_iteration():
    criteria = ConvergenceCriteria(tolerance=0.01, patience=2)

    assert not criteria.update(1.0, 1.001)
    assert not criteria.update(1.0, 1.1)
    assert not criteria.update(1.0, 1.001)
    assert criteria.update(1.0, 1.001)


def test_convergence_reset_clears_stable_iterations():
    criteria = ConvergenceCriteria(tolerance=0.01, patience=2)

    criteria.update(1.0, 1.001)
    criteria.reset()

    assert not criteria.update(1.0, 1.001)


def test_optimisation_config_rejects_invalid_seed():
    for seed in [-1, 1.5, "42", True]:
        with pytest.raises(ValueError, match="seed"):
            OptimisationConfig(seed=seed)


def test_evaluate_objective_rejects_complex_input():
    with pytest.raises(ValueError, match="real"):
        evaluate_objective(
            lambda x: np.sum(x),
            np.array([1.0 + 2.0j]),
        )


def test_evaluate_objective_rejects_non_finite_input():
    with pytest.raises(ValueError, match="finite"):
        evaluate_objective(
            lambda x: np.sum(x),
            np.array([np.inf]),
        )


def test_optimisation_result_rejects_invalid_history():
    with pytest.raises(ValueError, match="history entry"):
        OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=1,
            converged=True,
            history=[1.0, np.nan],
        )


def test_optimisation_result_rejects_invalid_metadata():
    with pytest.raises(TypeError, match="metadata"):
        OptimisationResult(
            x=np.array([1.0]),
            fun=1.0,
            iterations=1,
            converged=True,
            metadata=[],
        )