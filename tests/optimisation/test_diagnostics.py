"""Tests for Diagnostics."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from montecarlo.optimisation.diagnostics import (
    FunctionEvaluationCounter,
    analyse_hyperparameters,
    analyse_initial_conditions,
    check_gradient,
    check_numerical_stability,
    compare_convergence,
    compare_iterations,
    compare_with_scipy,
    constraint_violation,
    convergence_rate,
    numerical_gradient,
)


def quadratic(x):
    return float(np.sum(x**2))


def quadratic_gradient(x):
    return 2.0 * np.asarray(x, dtype=float)


def make_result(
    x=None,
    fun=0.0,
    iterations=10,
    converged=True,
    history=None,
):
    if x is None:
        x = np.array([1.0, 2.0])

    if history is None:
        history = [10.0, 5.0, 1.0]

    return SimpleNamespace(
        x=np.asarray(x, dtype=float),
        fun=fun,
        iterations=iterations,
        converged=converged,
        history=history,
    )


class DummyOptimiser:
    def __init__(self, offset=0.0):
        self.offset = offset
        self.call_count = 0

    def minimise(self, x0):
        self.call_count += 1

        x = np.asarray(x0, dtype=float)
        final_point = x + self.offset

        return make_result(
            x=final_point,
            fun=quadratic(final_point),
            iterations=5,
            converged=True,
            history=[10.0, 5.0, 1.0],
        )


class TestNumericalGradient:
    def test_calculates_gradient_of_quadratic_function(self):
        x = np.array([1.0, 2.0, 3.0])

        gradient = numerical_gradient(quadratic, x)

        np.testing.assert_allclose(
            gradient,
            [2.0, 4.0, 6.0],
            atol=1e-6,
        )

    def test_calculates_gradient_of_linear_function(self):
        def objective(x):
            return float(3.0 * x[0] + 4.0 * x[1])

        x = np.array([2.0, 5.0])

        gradient = numerical_gradient(objective, x)

        np.testing.assert_allclose(
            gradient,
            [3.0, 4.0],
            atol=1e-6,
        )

    def test_returns_numpy_array(self):
        gradient = numerical_gradient(
            quadratic,
            np.array([1.0, 2.0]),
        )

        assert isinstance(gradient, np.ndarray)

    def test_does_not_modify_initial_point(self):
        x = np.array([1.0, 2.0])
        original = x.copy()

        numerical_gradient(quadratic, x)

        np.testing.assert_array_equal(x, original)

    def test_accepts_custom_step(self):
        x = np.array([1.0, 2.0])

        gradient = numerical_gradient(
            quadratic,
            x,
            step=1e-5,
        )

        np.testing.assert_allclose(
            gradient,
            [2.0, 4.0],
            atol=1e-5,
        )

    def test_rejects_multidimensional_input(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0]])

        with pytest.raises(ValueError, match="one-dimensional"):
            numerical_gradient(quadratic, x)

    @pytest.mark.parametrize("step", [0.0, -1.0, -1e-6])
    def test_rejects_non_positive_step(self, step):
        with pytest.raises(ValueError, match="step must be positive"):
            numerical_gradient(quadratic, np.array([1.0]), step=step)

    def test_rejects_non_finite_gradient(self):
        def objective(x):
            return float("nan")

        with pytest.raises(FloatingPointError, match="non-finite"):
            numerical_gradient(
                objective,
                np.array([1.0, 2.0]),
            )


class TestCheckGradient:
    def test_correct_analytical_gradient_passes(self):
        result = check_gradient(
            quadratic,
            quadratic_gradient,
            np.array([1.0, 2.0]),
        )

        assert result["passed"] is True
        assert result["absolute_error"] < 1e-5
        assert result["relative_error"] < 1e-5

    def test_incorrect_analytical_gradient_fails(self):
        def incorrect_gradient(x):
            return np.array([10.0, 10.0])

        result = check_gradient(
            quadratic,
            incorrect_gradient,
            np.array([1.0, 2.0]),
        )

        assert result["passed"] is False
        assert result["absolute_error"] > 0.0

    def test_returns_expected_keys(self):
        result = check_gradient(
            quadratic,
            quadratic_gradient,
            np.array([1.0, 2.0]),
        )

        expected_keys = {
            "analytical_gradient",
            "numerical_gradient",
            "absolute_error",
            "relative_error",
            "passed",
        }

        assert set(result.keys()) == expected_keys

    def test_returns_gradient_arrays(self):
        result = check_gradient(
            quadratic,
            quadratic_gradient,
            np.array([1.0, 2.0]),
        )

        assert isinstance(result["analytical_gradient"], np.ndarray)
        assert isinstance(result["numerical_gradient"], np.ndarray)

    def test_rejects_different_gradient_shapes(self):
        def incorrect_gradient(x):
            return np.array([1.0])

        with pytest.raises(ValueError, match="same shape"):
            check_gradient(
                quadratic,
                incorrect_gradient,
                np.array([1.0, 2.0]),
            )

    def test_accepts_custom_tolerance(self):
        def approximate_gradient(x):
            return np.array([2.001, 4.001])

        result = check_gradient(
            quadratic,
            approximate_gradient,
            np.array([1.0, 2.0]),
            tolerance=1e-2,
        )

        assert result["passed"] is True

    def test_rejects_incorrect_gradient_with_strict_tolerance(self):
        def approximate_gradient(x):
            return np.array([2.001, 4.001])

        result = check_gradient(
            quadratic,
            approximate_gradient,
            np.array([1.0, 2.0]),
            tolerance=1e-8,
        )

        assert result["passed"] is False


class TestConvergenceRate:
    def test_calculates_convergence_statistics(self):
        history = [10.0, 6.0, 3.0, 2.0]

        result = convergence_rate(history)

        assert result["iterations"] == 3
        assert result["initial_value"] == 10.0
        assert result["final_value"] == 2.0
        assert result["average_change"] == pytest.approx(8.0 / 3.0)
        assert result["final_change"] == pytest.approx(1.0)
        assert result["convergence_ratio"] == pytest.approx(1.0 / 3.0)

    def test_handles_empty_history(self):
        result = convergence_rate([])

        assert result["iterations"] == 0
        assert result["initial_value"] is None
        assert result["final_value"] is None
        assert result["average_change"] is None
        assert result["final_change"] is None
        assert result["convergence_ratio"] is None

    def test_handles_single_value_history(self):
        result = convergence_rate([5.0])

        assert result["iterations"] == 0
        assert result["initial_value"] == 5.0
        assert result["final_value"] == 5.0
        assert result["average_change"] is None
        assert result["final_change"] is None
        assert result["convergence_ratio"] is None

    def test_handles_two_value_history(self):
        result = convergence_rate([10.0, 5.0])

        assert result["iterations"] == 1
        assert result["average_change"] == 5.0
        assert result["final_change"] == 5.0
        assert result["convergence_ratio"] is None

    def test_handles_zero_previous_change(self):
        result = convergence_rate([5.0, 5.0, 3.0])

        assert result["final_change"] == 2.0
        assert result["convergence_ratio"] is None

    def test_handles_increasing_objective_values(self):
        result = convergence_rate([1.0, 2.0, 4.0])

        assert result["average_change"] == pytest.approx(1.5)
        assert result["final_change"] == pytest.approx(2.0)

    def test_uses_absolute_changes(self):
        result = convergence_rate([5.0, 3.0, 4.0])

        assert result["average_change"] == pytest.approx(1.5)
        assert result["final_change"] == pytest.approx(1.0)

    def test_rejects_multidimensional_history(self):
        history = [[1.0, 2.0], [3.0, 4.0]]

        with pytest.raises(ValueError, match="one-dimensional"):
            convergence_rate(history)

    def test_rejects_non_finite_history(self):
        with pytest.raises(FloatingPointError, match="non-finite"):
            convergence_rate([1.0, np.nan, 3.0])


class TestCompareConvergence:
    def test_compares_multiple_results(self):
        results = [
            make_result(fun=1.0, iterations=5),
            make_result(fun=2.0, iterations=10, converged=False),
        ]

        comparisons = compare_convergence(results)

        assert len(comparisons) == 2
        assert comparisons[0]["result_index"] == 0
        assert comparisons[1]["result_index"] == 1

    def test_preserves_result_information(self):
        result = make_result(
            fun=12.5,
            iterations=20,
            converged=False,
        )

        comparisons = compare_convergence([result])

        assert comparisons[0]["converged"] is False
        assert comparisons[0]["iterations"] == 20
        assert comparisons[0]["final_objective"] == 12.5

    def test_includes_convergence_analysis(self):
        comparisons = compare_convergence([make_result()])

        analysis = comparisons[0]["convergence_analysis"]

        assert "iterations" in analysis
        assert "initial_value" in analysis
        assert "final_value" in analysis
        assert "average_change" in analysis

    def test_handles_empty_results(self):
        assert compare_convergence([]) == []


class TestConstraintViolation:
    def test_reports_feasible_point(self):
        x = np.array([1.0, 2.0])

        result = constraint_violation(
            x,
            inequality_constraints=[
                lambda x: x[0] - 2.0,
            ],
            equality_constraints=[
                lambda x: x[1] - 2.0,
            ],
        )

        assert result["feasible"] is True
        assert result["maximum_violation"] == 0.0
        assert result["inequality_violation"] == 0.0
        assert result["equality_violation"] == 0.0

    def test_reports_inequality_violation(self):
        x = np.array([3.0])

        result = constraint_violation(
            x,
            inequality_constraints=[
                lambda x: x[0] - 2.0,
            ],
        )

        assert result["feasible"] is False
        assert result["inequality_violation"] == pytest.approx(1.0)
        assert result["maximum_violation"] == pytest.approx(1.0)

    def test_reports_equality_violation(self):
        x = np.array([3.0])

        result = constraint_violation(
            x,
            equality_constraints=[
                lambda x: x[0] - 2.0,
            ],
        )

        assert result["feasible"] is False
        assert result["equality_violation"] == pytest.approx(1.0)
        assert result["maximum_violation"] == pytest.approx(1.0)

    def test_reports_multiple_violations(self):
        x = np.array([3.0, 4.0])

        result = constraint_violation(
            x,
            inequality_constraints=[
                lambda x: x[0] - 2.0,
                lambda x: x[1] - 1.0,
            ],
            equality_constraints=[
                lambda x: x[0] - 1.0,
            ],
        )

        assert result["inequality_violation"] == pytest.approx(4.0)
        assert result["equality_violation"] == pytest.approx(2.0)
        assert result["maximum_violation"] == pytest.approx(3.0)

    def test_ignores_satisfied_inequalities(self):
        x = np.array([1.0])

        result = constraint_violation(
            x,
            inequality_constraints=[
                lambda x: x[0] - 2.0,
            ],
        )

        assert result["inequality_values"][0] == pytest.approx(-1.0)
        assert result["inequality_violation"] == 0.0
        assert result["feasible"] is True

    def test_returns_constraint_values(self):
        x = np.array([2.0, 3.0])

        result = constraint_violation(
            x,
            inequality_constraints=[
                lambda x: x[0] - 1.0,
            ],
            equality_constraints=[
                lambda x: x[1] - 3.0,
            ],
        )

        np.testing.assert_allclose(
            result["inequality_values"],
            [1.0],
        )

        np.testing.assert_allclose(
            result["equality_values"],
            [0.0],
        )

    def test_handles_no_constraints(self):
        result = constraint_violation(np.array([1.0, 2.0]))

        assert result["feasible"] is True
        assert result["inequality_violation"] == 0.0
        assert result["equality_violation"] == 0.0
        assert result["maximum_violation"] == 0.0

    def test_handles_empty_constraint_lists(self):
        result = constraint_violation(
            np.array([1.0]),
            inequality_constraints=[],
            equality_constraints=[],
        )

        assert result["feasible"] is True

    def test_rejects_non_finite_inequality_values(self):
        with pytest.raises(FloatingPointError, match="non-finite"):
            constraint_violation(
                np.array([1.0]),
                inequality_constraints=[
                    lambda x: np.nan,
                ],
            )

    def test_rejects_non_finite_equality_values(self):
        with pytest.raises(FloatingPointError, match="non-finite"):
            constraint_violation(
                np.array([1.0]),
                equality_constraints=[
                    lambda x: np.inf,
                ],
            )

    def test_accepts_small_violation_within_feasibility_tolerance(self):
        result = constraint_violation(
            np.array([1.0]),
            equality_constraints=[
                lambda x: 1e-9,
            ],
        )

        assert result["feasible"] is True


class TestCompareIterations:
    def test_compares_multiple_results(self):
        results = [
            make_result(fun=1.0, iterations=5),
            make_result(fun=2.0, iterations=10, converged=False),
        ]

        comparisons = compare_iterations(results)

        assert len(comparisons) == 2
        assert comparisons[0]["result_index"] == 0
        assert comparisons[1]["result_index"] == 1

    def test_preserves_iteration_information(self):
        result = make_result(
            fun=5.5,
            iterations=25,
            converged=False,
        )

        comparisons = compare_iterations([result])

        assert comparisons[0]["iterations"] == 25
        assert comparisons[0]["converged"] is False
        assert comparisons[0]["final_objective"] == 5.5

    def test_handles_empty_results(self):
        assert compare_iterations([]) == []


class TestFunctionEvaluationCounter:
    def test_counts_objective_calls(self):
        counter = FunctionEvaluationCounter(quadratic)

        counter(np.array([1.0, 2.0]))
        counter(np.array([2.0, 3.0]))
        counter(np.array([3.0, 4.0]))

        assert counter.count == 3

    def test_returns_objective_value(self):
        counter = FunctionEvaluationCounter(quadratic)

        result = counter(np.array([3.0, 4.0]))

        assert result == pytest.approx(25.0)

    def test_returns_float(self):
        counter = FunctionEvaluationCounter(quadratic)

        result = counter(np.array([1.0, 2.0]))

        assert isinstance(result, float)

    def test_reset_clears_count(self):
        counter = FunctionEvaluationCounter(quadratic)

        counter(np.array([1.0]))
        counter(np.array([2.0]))

        counter.reset()

        assert counter.count == 0

    def test_can_count_again_after_reset(self):
        counter = FunctionEvaluationCounter(quadratic)

        counter(np.array([1.0]))
        counter.reset()
        counter(np.array([2.0]))

        assert counter.count == 1

    def test_calls_wrapped_objective(self):
        calls = []

        def objective(x):
            calls.append(np.asarray(x).copy())
            return float(np.sum(x))

        counter = FunctionEvaluationCounter(objective)

        counter(np.array([1.0, 2.0]))

        assert len(calls) == 1
        np.testing.assert_array_equal(calls[0], [1.0, 2.0])

    def test_propagates_objective_exception(self):
        def objective(x):
            raise RuntimeError("Objective failed")

        counter = FunctionEvaluationCounter(objective)

        with pytest.raises(RuntimeError, match="Objective failed"):
            counter(np.array([1.0]))

        assert counter.count == 1


class TestAnalyseInitialConditions:
    def test_runs_optimiser_from_each_initial_point(self):
        initial_points = [
            np.array([1.0, 2.0]),
            np.array([3.0, 4.0]),
            np.array([5.0, 6.0]),
        ]

        results = analyse_initial_conditions(
            lambda: DummyOptimiser(),
            initial_points,
        )

        assert len(results) == 3

    def test_records_initial_points(self):
        initial_points = [
            np.array([1.0, 2.0]),
            np.array([3.0, 4.0]),
        ]

        results = analyse_initial_conditions(
            lambda: DummyOptimiser(),
            initial_points,
        )

        np.testing.assert_array_equal(
            results[0]["initial_point"],
            [1.0, 2.0],
        )

        np.testing.assert_array_equal(
            results[1]["initial_point"],
            [3.0, 4.0],
        )

    def test_records_final_points(self):
        initial_points = [
            np.array([1.0, 2.0]),
            np.array([3.0, 4.0]),
        ]

        results = analyse_initial_conditions(
            lambda: DummyOptimiser(offset=1.0),
            initial_points,
        )

        np.testing.assert_array_equal(
            results[0]["final_point"],
            [2.0, 3.0],
        )

        np.testing.assert_array_equal(
            results[1]["final_point"],
            [4.0, 5.0],
        )

    def test_records_optimisation_information(self):
        results = analyse_initial_conditions(
            lambda: DummyOptimiser(),
            [np.array([1.0, 2.0])],
        )

        result = results[0]

        assert "final_objective" in result
        assert "iterations" in result
        assert "converged" in result

    def test_creates_fresh_optimiser_for_each_point(self):
        created_optimisers = []

        def factory():
            optimiser = DummyOptimiser()
            created_optimisers.append(optimiser)
            return optimiser

        analyse_initial_conditions(
            factory,
            [
                np.array([1.0]),
                np.array([2.0]),
                np.array([3.0]),
            ],
        )

        assert len(created_optimisers) == 3
        assert len({id(item) for item in created_optimisers}) == 3

    def test_does_not_modify_initial_points(self):
        initial_points = [
            np.array([1.0, 2.0]),
            np.array([3.0, 4.0]),
        ]

        originals = [point.copy() for point in initial_points]

        analyse_initial_conditions(
            lambda: DummyOptimiser(),
            initial_points,
        )

        for point, original in zip(initial_points, originals):
            np.testing.assert_array_equal(point, original)

    def test_handles_empty_initial_points(self):
        results = analyse_initial_conditions(
            lambda: DummyOptimiser(),
            [],
        )

        assert results == []


class TestAnalyseHyperparameters:
    def test_runs_optimiser_for_each_parameter(self):
        parameter_values = [0.1, 0.5, 1.0]

        results = analyse_hyperparameters(
            lambda parameter: DummyOptimiser(parameter),
            parameter_values,
            np.array([1.0, 2.0]),
        )

        assert len(results) == 3

    def test_records_parameter_values(self):
        parameter_values = [0.1, 0.5, 1.0]

        results = analyse_hyperparameters(
            lambda parameter: DummyOptimiser(parameter),
            parameter_values,
            np.array([1.0]),
        )

        recorded = [result["parameter"] for result in results]

        assert recorded == parameter_values

    def test_records_final_points(self):
        results = analyse_hyperparameters(
            lambda parameter: DummyOptimiser(parameter),
            [1.0, 2.0],
            np.array([3.0]),
        )

        np.testing.assert_array_equal(
            results[0]["final_point"],
            [4.0],
        )

        np.testing.assert_array_equal(
            results[1]["final_point"],
            [5.0],
        )

    def test_records_optimisation_information(self):
        results = analyse_hyperparameters(
            lambda parameter: DummyOptimiser(),
            [0.1],
            np.array([1.0, 2.0]),
        )

        result = results[0]

        assert result["final_objective"] == pytest.approx(5.0)
        assert result["iterations"] == 5
        assert result["converged"] is True

    def test_creates_fresh_optimiser_for_each_parameter(self):
        created_optimisers = []

        def factory(parameter):
            optimiser = DummyOptimiser(parameter)
            created_optimisers.append(optimiser)
            return optimiser

        analyse_hyperparameters(
            factory,
            [0.1, 0.2, 0.3],
            np.array([1.0]),
        )

        assert len(created_optimisers) == 3
        assert len({id(item) for item in created_optimisers}) == 3

    def test_converts_parameter_to_float(self):
        results = analyse_hyperparameters(
            lambda parameter: DummyOptimiser(),
            [1],
            np.array([1.0]),
        )

        assert results[0]["parameter"] == 1.0
        assert isinstance(results[0]["parameter"], float)

    def test_handles_empty_parameter_values(self):
        results = analyse_hyperparameters(
            lambda parameter: DummyOptimiser(),
            [],
            np.array([1.0]),
        )

        assert results == []


class TestCheckNumericalStability:
    def test_reports_finite_values(self):
        values = np.array([1.0, 2.0, 3.0])

        result = check_numerical_stability(values)

        assert result["all_finite"] is True
        assert result["contains_nan"] is False
        assert result["contains_infinity"] is False

    def test_reports_nan_values(self):
        values = np.array([1.0, np.nan, 3.0])

        result = check_numerical_stability(values)

        assert result["contains_nan"] is True
        assert result["all_finite"] is False

    def test_reports_infinite_values(self):
        values = np.array([1.0, np.inf, 3.0])

        result = check_numerical_stability(values)

        assert result["contains_infinity"] is True
        assert result["all_finite"] is False

    def test_reports_negative_infinity(self):
        values = np.array([1.0, -np.inf])

        result = check_numerical_stability(values)

        assert result["contains_infinity"] is True
        assert result["all_finite"] is False

    def test_calculates_minimum_and_maximum(self):
        values = np.array([-5.0, 2.0, 10.0])

        result = check_numerical_stability(values)

        assert result["minimum"] == -5.0
        assert result["maximum"] == 10.0

    def test_calculates_maximum_absolute_value(self):
        values = np.array([-10.0, 2.0, 5.0])

        result = check_numerical_stability(values)

        assert result["maximum_absolute_value"] == 10.0

    def test_ignores_non_finite_values_when_calculating_extrema(self):
        values = np.array([1.0, np.nan, np.inf, -3.0])

        result = check_numerical_stability(values)

        assert result["minimum"] == -3.0
        assert result["maximum"] == 1.0
        assert result["maximum_absolute_value"] == 3.0

    def test_handles_all_non_finite_values(self):
        values = np.array([np.nan, np.inf, -np.inf])

        result = check_numerical_stability(values)

        assert result["all_finite"] is False
        assert result["minimum"] is None
        assert result["maximum"] is None
        assert result["maximum_absolute_value"] is None

    def test_handles_empty_array(self):
        result = check_numerical_stability(np.array([]))

        assert result["all_finite"] is True
        assert result["contains_nan"] is False
        assert result["contains_infinity"] is False
        assert result["minimum"] is None
        assert result["maximum"] is None
        assert result["maximum_absolute_value"] is None

    def test_returns_expected_keys(self):
        result = check_numerical_stability(
            np.array([1.0, 2.0])
        )

        expected_keys = {
            "contains_nan",
            "contains_infinity",
            "all_finite",
            "minimum",
            "maximum",
            "maximum_absolute_value",
        }

        assert set(result.keys()) == expected_keys


class TestCompareWithScipy:
    def test_reports_clear_error_when_scipy_is_unavailable(self, monkeypatch):
        original_import = __import__

        def import_without_scipy(name, *args, **kwargs):
            if name == "scipy.optimize":
                raise ImportError("SciPy unavailable")

            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(
            "builtins.__import__",
            import_without_scipy,
        )

        with pytest.raises(ImportError, match="SciPy is required"):
            compare_with_scipy(
                quadratic,
                np.array([1.0, 2.0]),
            )

    def test_calls_scipy_minimise(self, monkeypatch):
        calls = {}

        def fake_minimise(objective, initial_point, method):
            calls["objective"] = objective
            calls["initial_point"] = initial_point.copy()
            calls["method"] = method

            return SimpleNamespace(
                x=np.array([0.0, 0.0]),
                fun=0.0,
                nit=5,
                nfev=10,
                success=True,
                message="Converged",
            )

        scipy_module = ModuleType("scipy")
        optimize_module = ModuleType("scipy.optimize")
        optimize_module.minimize = fake_minimise
        scipy_module.optimize = optimize_module

        monkeypatch.setitem(sys.modules, "scipy", scipy_module)
        monkeypatch.setitem(sys.modules, "scipy.optimize", optimize_module)

        result = compare_with_scipy(
            quadratic,
            np.array([1.0, 2.0]),
        )

        assert calls["method"] == "BFGS"
        assert calls["objective"] is quadratic

        np.testing.assert_array_equal(
            calls["initial_point"],
            [1.0, 2.0],
        )

        assert result["final_objective"] == 0.0
        assert result["iterations"] == 5
        assert result["function_evaluations"] == 10
        assert result["converged"] is True
        assert result["message"] == "Converged"

    def test_accepts_custom_method(self, monkeypatch):
        calls = {}

        def fake_minimise(objective, initial_point, method):
            calls["method"] = method

            return SimpleNamespace(
                x=np.array([1.0]),
                fun=1.0,
                nit=2,
                nfev=4,
                success=False,
                message="Maximum iterations reached",
            )

        scipy_module = ModuleType("scipy")
        optimize_module = ModuleType("scipy.optimize")
        optimize_module.minimize = fake_minimise
        scipy_module.optimize = optimize_module

        monkeypatch.setitem(sys.modules, "scipy", scipy_module)
        monkeypatch.setitem(sys.modules, "scipy.optimize", optimize_module)

        result = compare_with_scipy(
            quadratic,
            np.array([2.0]),
            method="Nelder-Mead",
        )

        assert calls["method"] == "Nelder-Mead"
        assert result["method"] == "Nelder-Mead"
        assert result["converged"] is False

    def test_returns_expected_keys(self, monkeypatch):
        def fake_minimise(objective, initial_point, method):
            return SimpleNamespace(
                x=np.array([0.0]),
                fun=0.0,
                nit=1,
                nfev=2,
                success=True,
                message="Success",
            )

        scipy_module = ModuleType("scipy")
        optimize_module = ModuleType("scipy.optimize")
        optimize_module.minimize = fake_minimise
        scipy_module.optimize = optimize_module

        monkeypatch.setitem(sys.modules, "scipy", scipy_module)
        monkeypatch.setitem(sys.modules, "scipy.optimize", optimize_module)

        result = compare_with_scipy(
            quadratic,
            np.array([1.0]),
        )

        expected_keys = {
            "method",
            "final_point",
            "final_objective",
            "iterations",
            "function_evaluations",
            "converged",
            "message",
        }

        assert set(result.keys()) == expected_keys

    def test_returns_numpy_final_point(self, monkeypatch):
        def fake_minimise(objective, initial_point, method):
            return SimpleNamespace(
                x=[0.0, 0.0],
                fun=0.0,
                nit=1,
                nfev=2,
                success=True,
                message="Success",
            )

        scipy_module = ModuleType("scipy")
        optimize_module = ModuleType("scipy.optimize")
        optimize_module.minimize = fake_minimise
        scipy_module.optimize = optimize_module

        monkeypatch.setitem(sys.modules, "scipy", scipy_module)
        monkeypatch.setitem(sys.modules, "scipy.optimize", optimize_module)

        result = compare_with_scipy(
            quadratic,
            np.array([1.0, 2.0]),
        )

        assert isinstance(result["final_point"], np.ndarray)
        np.testing.assert_array_equal(
            result["final_point"],
            [0.0, 0.0],
        )

    def test_does_not_modify_initial_point(self, monkeypatch):
        def fake_minimise(objective, initial_point, method):
            return SimpleNamespace(
                x=np.array([0.0]),
                fun=0.0,
                nit=1,
                nfev=2,
                success=True,
                message="Success",
            )

        scipy_module = ModuleType("scipy")
        optimize_module = ModuleType("scipy.optimize")
        optimize_module.minimize = fake_minimise
        scipy_module.optimize = optimize_module

        monkeypatch.setitem(sys.modules, "scipy", scipy_module)
        monkeypatch.setitem(sys.modules, "scipy.optimize", optimize_module)

        initial_point = np.array([1.0, 2.0])
        original = initial_point.copy()

        compare_with_scipy(
            quadratic,
            initial_point,
        )

        np.testing.assert_array_equal(initial_point, original)