
"""
Tests for constrained optimisation algorithms.

Run with:
    pytest tests/optimisation/test_constrained.py -v
"""

import numpy as np
import pytest

from montecarlo.optimisation.base import (
    OptimisationConfig,
    OptimisationResult,
)

from montecarlo.optimisation.constrained import (
    ConstraintFunction,
    ProjectionFunction,
    PenaltyMethod,
    BarrierMethod,
    InteriorPointMethod,
    AugmentedLagrangianMethod,
    ProjectedGradientDescent,
    ActiveSetMethod,
    LagrangeMultiplierMethod,
    KKTConditions,
    SequentialQuadraticProgramming,
    LinearProgramming,
    QuadraticProgramming,
    ConvexOptimisation,
    _validate_initial_point,
    _validate_bounds,
    _validate_constraints,
    _constraint_values,
    _numerical_gradient,
    _numerical_hessian,
    _constraint_jacobian,
    _make_result,
    _project_bounds,
    _constraint_violation,
    _penalised_objective,
    _gradient_descent,
    _apply_projection,
)

# Shared test helpers

def quadratic(x):
    """Simple convex quadratic with minimum at the origin."""
    return float(np.sum(x**2))


def shifted_quadratic(x):
    """Convex quadratic with minimum at [1, 1]."""
    return float(np.sum((x - 1.0)**2))


def make_config(
    max_iterations=200,
    tolerance=1e-6,
    learning_rate=0.1,
):
    return OptimisationConfig(
        max_iterations=max_iterations,
        tolerance=tolerance,
        learning_rate=learning_rate,
    )


# Type aliases

class TestTypeAliases:

    def test_constraint_function_accepts_callable(self):
        constraint: ConstraintFunction = lambda x: float(x[0] - 1.0)

        assert callable(constraint)

    def test_projection_function_accepts_callable(self):
        projection: ProjectionFunction = lambda x: np.maximum(x, 0.0)

        assert callable(projection)


# Initial point validation

class TestValidateInitialPoint:

    def test_accepts_numpy_array(self):
        x = np.array([1.0, 2.0])

        result = _validate_initial_point(x)

        np.testing.assert_array_equal(result, x)

    def test_accepts_list(self):
        result = _validate_initial_point([1, 2, 3])

        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])
        assert result.dtype == np.float64

    def test_returns_copy(self):
        x = np.array([1.0, 2.0])

        result = _validate_initial_point(x)
        result[0] = 99.0

        assert x[0] == 1.0

    def test_rejects_empty_array(self):
        with pytest.raises(ValueError, match="non-empty"):
            _validate_initial_point(np.array([]))

    def test_rejects_scalar(self):
        with pytest.raises(ValueError, match="non-empty 1D"):
            _validate_initial_point(1.0)

    @pytest.mark.parametrize(
        "x",
        [
            np.array([[1.0, 2.0]]),
            np.array([[1.0], [2.0]]),
            np.array([[[1.0]]]),
        ],
    )
    def test_rejects_non_one_dimensional_array(self, x):
        with pytest.raises(ValueError, match="non-empty 1D"):
            _validate_initial_point(x)

    @pytest.mark.parametrize(
        "x",
        [
            [np.nan],
            [np.inf],
            [-np.inf],
            [1.0, np.nan],
        ],
    )
    def test_rejects_non_finite_values(self, x):
        with pytest.raises(ValueError, match="finite"):
            _validate_initial_point(x)


# Bounds validation

class TestValidateBounds:

    def test_accepts_array_bounds(self):
        lower = np.array([-1.0, 0.0])
        upper = np.array([1.0, 2.0])

        result_lower, result_upper = _validate_bounds(
            (lower, upper),
            dimension=2,
        )

        np.testing.assert_array_equal(result_lower, lower)
        np.testing.assert_array_equal(result_upper, upper)

    def test_accepts_scalar_bounds(self):
        lower, upper = _validate_bounds(
            (-1.0, 1.0),
            dimension=3,
        )

        np.testing.assert_array_equal(lower, [-1.0, -1.0, -1.0])
        np.testing.assert_array_equal(upper, [1.0, 1.0, 1.0])

    def test_accepts_list_bounds(self):
        lower, upper = _validate_bounds(
            ([-1, 0], [1, 2]),
            dimension=2,
        )

        np.testing.assert_array_equal(lower, [-1.0, 0.0])
        np.testing.assert_array_equal(upper, [1.0, 2.0])

    def test_returns_float_arrays(self):
        lower, upper = _validate_bounds(
            ([0, 0], [1, 1]),
            dimension=2,
        )

        assert lower.dtype == np.float64
        assert upper.dtype == np.float64

    def test_rejects_wrong_lower_bound_dimension(self):
        with pytest.raises(ValueError, match="dimension"):
            _validate_bounds(
                ([0.0], [1.0, 1.0]),
                dimension=2,
            )

    def test_rejects_wrong_upper_bound_dimension(self):
        with pytest.raises(ValueError, match="dimension"):
            _validate_bounds(
                ([0.0, 0.0], [1.0]),
                dimension=2,
            )

    def test_rejects_equal_bounds(self):
        with pytest.raises(ValueError, match="below"):
            _validate_bounds(
                ([1.0], [1.0]),
                dimension=1,
            )

    def test_rejects_reversed_bounds(self):
        with pytest.raises(ValueError, match="below"):
            _validate_bounds(
                ([2.0], [1.0]),
                dimension=1,
            )

    def test_rejects_non_finite_lower_bound(self):
        with pytest.raises(ValueError, match="finite"):
            _validate_bounds(
                ([np.inf], [2.0]),
                dimension=1,
            )

    def test_rejects_non_finite_upper_bound(self):
        with pytest.raises(ValueError, match="finite"):
            _validate_bounds(
                ([0.0], [np.nan]),
                dimension=1,
            )


# Constraint validation and evaluation

class TestValidateConstraints:

    def test_none_returns_empty_tuple(self):
        assert _validate_constraints(None) == ()

    def test_empty_list_returns_empty_tuple(self):
        assert _validate_constraints([]) == ()

    def test_accepts_list_of_callables(self):
        constraints = [
            lambda x: float(x[0]),
            lambda x: float(x[1]),
        ]

        result = _validate_constraints(constraints)

        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_accepts_tuple_of_callables(self):
        constraints = (
            lambda x: float(x[0]),
            lambda x: float(x[1]),
        )

        assert len(_validate_constraints(constraints)) == 2

    def test_rejects_other_container_types(self):
        with pytest.raises(TypeError, match="list or tuple"):
            _validate_constraints(
                {lambda x: float(x[0])}
            )

    def test_rejects_non_callable_constraint(self):
        with pytest.raises(TypeError, match="callable"):
            _validate_constraints([123])

    def test_rejects_mixed_callable_and_non_callable(self):
        with pytest.raises(TypeError, match="callable"):
            _validate_constraints([
                lambda x: float(x[0]),
                123,
            ])


class TestConstraintValues:

    def test_evaluates_multiple_constraints(self):
        constraints = [
            lambda x: float(x[0] - 1.0),
            lambda x: float(x[1] + 2.0),
        ]

        result = _constraint_values(
            constraints,
            np.array([2.0, 3.0]),
        )

        np.testing.assert_allclose(result, [1.0, 5.0])

    def test_empty_constraints_return_empty_array(self):
        result = _constraint_values(
            [],
            np.array([1.0, 2.0]),
        )

        assert result.shape == (0,)
        assert result.dtype == np.float64

    def test_passes_copy_to_constraint(self):
        original = np.array([1.0, 2.0])

        def constraint(x):
            x[0] = 99.0
            return float(x[0])

        _constraint_values([constraint], original)

        np.testing.assert_array_equal(original, [1.0, 2.0])

    def test_rejects_non_finite_constraint_value(self):
        constraints = [lambda x: np.nan]

        with pytest.raises(ValueError, match="finite"):
            _constraint_values(constraints, np.array([1.0]))

    def test_rejects_infinite_constraint_value(self):
        constraints = [lambda x: np.inf]

        with pytest.raises(ValueError, match="finite"):
            _constraint_values(constraints, np.array([1.0]))


# Numerical derivatives

class TestNumericalGradient:

    def test_gradient_of_quadratic(self):
        function = lambda x: np.sum(x**2)
        x = np.array([2.0, 3.0])

        gradient = _numerical_gradient(function, x)

        np.testing.assert_allclose(
            gradient,
            [4.0, 6.0],
            rtol=1e-6,
            atol=1e-6,
        )

    def test_gradient_of_linear_function(self):
        function = lambda x: 3.0 * x[0] - 2.0 * x[1]
        x = np.array([1.0, 4.0])

        gradient = _numerical_gradient(function, x)

        np.testing.assert_allclose(
            gradient,
            [3.0, -2.0],
            atol=1e-8,
        )

    def test_gradient_of_shifted_quadratic(self):
        function = lambda x: np.sum((x - 2.0)**2)
        x = np.array([3.0, 4.0])

        gradient = _numerical_gradient(function, x)

        np.testing.assert_allclose(
            gradient,
            [2.0, 4.0],
            atol=1e-6,
        )

    def test_gradient_accepts_custom_step(self):
        function = lambda x: np.sum(x**2)
        x = np.array([1.0, 2.0])

        gradient = _numerical_gradient(
            function,
            x,
            step=1e-4,
        )

        np.testing.assert_allclose(
            gradient,
            [2.0, 4.0],
            atol=1e-7,
        )

    def test_gradient_does_not_modify_input(self):
        x = np.array([1.0, 2.0])
        original = x.copy()

        _numerical_gradient(lambda z: np.sum(z**2), x)

        np.testing.assert_array_equal(x, original)

    def test_gradient_shape_matches_input(self):
        x = np.array([1.0, 2.0, 3.0])

        result = _numerical_gradient(
            lambda z: np.sum(z**2),
            x,
        )

        assert result.shape == x.shape

    @pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_objective_values(self, invalid_value):
        def objective(x):
            return invalid_value

        with pytest.raises(ValueError, match="finite"):
            _numerical_gradient(
                objective,
                np.array([1.0, 2.0]),
            )


class TestNumericalHessian:

    def test_hessian_of_quadratic(self):
        function = lambda x: np.sum(x**2)
        x = np.array([1.0, 2.0])

        hessian = _numerical_hessian(function, x)

        np.testing.assert_allclose(
            hessian,
            2.0 * np.eye(2),
            atol=1e-5,
        )

    def test_hessian_of_weighted_quadratic(self):
        function = lambda x: 3.0 * x[0]**2 + 5.0 * x[1]**2
        x = np.array([1.0, 2.0])

        hessian = _numerical_hessian(function, x)

        np.testing.assert_allclose(
            hessian,
            np.diag([6.0, 10.0]),
            atol=1e-4,
        )

    def test_hessian_of_cross_term(self):
        function = lambda x: x[0]**2 + 3.0 * x[0] * x[1] + 2.0 * x[1]**2
        x = np.array([1.0, 2.0])

        expected = np.array([
            [2.0, 3.0],
            [3.0, 4.0],
        ])

        hessian = _numerical_hessian(function, x)

        np.testing.assert_allclose(
            hessian,
            expected,
            atol=1e-4,
        )

    def test_hessian_is_symmetric(self):
        function = lambda x: x[0]**2 + x[0] * x[1] + 4.0 * x[1]**2

        hessian = _numerical_hessian(
            function,
            np.array([1.0, 2.0]),
        )

        np.testing.assert_allclose(hessian, hessian.T)

    def test_hessian_shape(self):
        x = np.array([1.0, 2.0, 3.0])

        hessian = _numerical_hessian(
            lambda z: np.sum(z**2),
            x,
        )

        assert hessian.shape == (3, 3)

    def test_hessian_does_not_modify_input(self):
        x = np.array([1.0, 2.0])
        original = x.copy()

        _numerical_hessian(lambda z: np.sum(z**2), x)

        np.testing.assert_array_equal(x, original)


class TestConstraintJacobian:

    def test_jacobian_of_linear_constraints(self):
        constraints = [
            lambda x: float(x[0] + 2.0 * x[1]),
            lambda x: float(3.0 * x[0] - x[1]),
        ]

        jacobian = _constraint_jacobian(
            constraints,
            np.array([1.0, 2.0]),
        )

        expected = np.array([
            [1.0, 2.0],
            [3.0, -1.0],
        ])

        np.testing.assert_allclose(
            jacobian,
            expected,
            atol=1e-8,
        )

    def test_empty_constraints_return_correct_shape(self):
        result = _constraint_jacobian(
            [],
            np.array([1.0, 2.0, 3.0]),
        )

        assert result.shape == (0, 3)

    def test_jacobian_of_nonlinear_constraint(self):
        constraints = [
            lambda x: float(x[0]**2 + x[1]**2),
        ]

        jacobian = _constraint_jacobian(
            constraints,
            np.array([2.0, 3.0]),
        )

        np.testing.assert_allclose(
            jacobian,
            [[4.0, 6.0]],
            atol=1e-6,
        )


# Result construction

class TestMakeResult:

    def test_creates_optimisation_result(self):
        result = _make_result(
            x=np.array([1.0, 2.0]),
            fun=5.0,
            iterations=10,
            converged=True,
            history=[10.0, 5.0],
            message="Completed",
        )

        assert isinstance(result, OptimisationResult)
        np.testing.assert_array_equal(result.x, [1.0, 2.0])
        assert result.fun == pytest.approx(5.0)
        assert result.iterations == 10
        assert result.converged is True
        assert result.history == [10.0, 5.0]
        assert result.message == "Completed"

    def test_defaults_metadata_to_empty_dictionary(self):
        result = _make_result(
            x=np.array([1.0]),
            fun=1.0,
            iterations=1,
            converged=True,
            history=[],
            message="Done",
        )

        assert result.metadata == {}

    def test_preserves_supplied_metadata(self):
        metadata = {"constraint_violation": 0.0}

        result = _make_result(
            x=np.array([1.0]),
            fun=1.0,
            iterations=1,
            converged=True,
            history=[],
            message="Done",
            metadata=metadata,
        )

        assert result.metadata == metadata


# Projection and constraint violation

class TestProjectBounds:

    def test_projects_values_inside_bounds(self):
        x = np.array([-2.0, 0.5, 3.0])
        lower = np.array([-1.0, 0.0, 0.0])
        upper = np.array([1.0, 1.0, 2.0])

        result = _project_bounds(x, lower, upper)

        np.testing.assert_array_equal(result, [-1.0, 0.5, 2.0])

    def test_leaves_feasible_point_unchanged(self):
        x = np.array([0.0, 0.5])

        result = _project_bounds(
            x,
            np.array([-1.0, 0.0]),
            np.array([1.0, 1.0]),
        )

        np.testing.assert_array_equal(result, x)

    def test_projects_to_boundary(self):
        result = _project_bounds(
            np.array([-5.0]),
            np.array([0.0]),
            np.array([10.0]),
        )

        np.testing.assert_array_equal(result, [0.0])

class TestApplyProjection:

    def test_accepts_valid_projection(self):
        x = np.array([-1.0, 2.0])

        result = _apply_projection(
            lambda z: np.maximum(z, 0.0),
            x,
        )

        np.testing.assert_array_equal(result, [0.0, 2.0])

    def test_rejects_wrong_shape(self):
        x = np.array([1.0, 2.0])

        with pytest.raises(ValueError, match="shape"):
            _apply_projection(
                lambda z: np.array([1.0]),
                x,
            )

    @pytest.mark.parametrize(
        "invalid_output",
        [
            np.array([np.nan, 1.0]),
            np.array([np.inf, 1.0]),
            np.array([-np.inf, 1.0]),
        ],
    )
    def test_rejects_non_finite_output(self, invalid_output):
        with pytest.raises(ValueError, match="finite"):
            _apply_projection(
                lambda z: invalid_output,
                np.array([1.0, 2.0]),
            )

    def test_rejects_complex_output(self):
        with pytest.raises(ValueError, match="real"):
            _apply_projection(
                lambda z: np.array([1.0 + 1.0j, 2.0]),
                np.array([1.0, 2.0]),
            )

    def test_does_not_modify_input(self):
        x = np.array([-1.0, 2.0])
        original = x.copy()

        _apply_projection(
            lambda z: np.maximum(z, 0.0),
            x,
        )

        np.testing.assert_array_equal(x, original)

class TestConstraintViolation:

    def test_no_violation(self):
        result = _constraint_violation(
            np.array([-1.0, 0.0]),
            np.array([0.0]),
        )

        assert result == pytest.approx(0.0)

    def test_inequality_violation(self):
        result = _constraint_violation(
            np.array([2.0, -1.0]),
            np.array([]),
        )

        assert result == pytest.approx(4.0)

    def test_equality_violation(self):
        result = _constraint_violation(
            np.array([]),
            np.array([3.0, 4.0]),
        )

        assert result == pytest.approx(25.0)

    def test_combines_inequality_and_equality_violations(self):
        result = _constraint_violation(
            np.array([2.0, -1.0]),
            np.array([3.0]),
        )

        assert result == pytest.approx(13.0)

    def test_returns_float(self):
        result = _constraint_violation(
            np.array([]),
            np.array([]),
        )

        assert isinstance(result, float)


# Penalised objective

class TestPenalisedObjective:

    def test_no_constraints_returns_original_objective(self):
        objective = lambda x: float(np.sum(x**2))

        penalised = _penalised_objective(
            objective,
            [],
            [],
            penalty=10.0,
        )

        x = np.array([2.0, 3.0])

        assert penalised(x) == pytest.approx(objective(x))

    def test_penalises_inequality_violation(self):
        objective = lambda x: 0.0
        inequality = [lambda x: float(x[0] - 1.0)]

        penalised = _penalised_objective(
            objective,
            inequality,
            [],
            penalty=10.0,
        )

        # Violation is 1, so penalty = 0.5 * 10 * 1².
        assert penalised(np.array([2.0])) == pytest.approx(5.0)

    def test_does_not_penalise_satisfied_inequality(self):
        objective = lambda x: 3.0
        inequality = [lambda x: float(x[0] - 1.0)]

        penalised = _penalised_objective(
            objective,
            inequality,
            [],
            penalty=10.0,
        )

        assert penalised(np.array([0.0])) == pytest.approx(3.0)

    def test_penalises_equality_violation(self):
        objective = lambda x: 0.0
        equality = [lambda x: float(x[0] - 2.0)]

        penalised = _penalised_objective(
            objective,
            [],
            equality,
            penalty=4.0,
        )

        # Violation is 1, so penalty = 0.5 * 4 * 1².
        assert penalised(np.array([3.0])) == pytest.approx(2.0)

    def test_combines_multiple_constraint_penalties(self):
        objective = lambda x: 1.0
        inequality = [lambda x: float(x[0] - 1.0)]
        equality = [lambda x: float(x[1] - 2.0)]

        penalised = _penalised_objective(
            objective,
            inequality,
            equality,
            penalty=2.0,
        )

        # Both constraint violations have magnitude 1.
        assert penalised(np.array([2.0, 3.0])) == pytest.approx(3.0)


# Shared gradient descent

class TestGradientDescent:

    def test_minimises_simple_quadratic(self):
        result = _gradient_descent(
            quadratic,
            np.array([2.0, -3.0]),
            make_config(),
        )

        x, value, history, converged, iterations = result

        assert value < 1e-4
        assert np.linalg.norm(x) < 0.02
        assert converged
        assert iterations <= 200
        assert len(history) >= 1

    def test_history_is_non_increasing(self):
        result = _gradient_descent(
            quadratic,
            np.array([2.0, 3.0]),
            make_config(),
        )

        history = result[2]

        assert all(
            later <= earlier
            for earlier, later in zip(history, history[1:])
        )

    def test_history_starts_at_initial_objective(self):
        x0 = np.array([2.0, 3.0])

        result = _gradient_descent(
            quadratic,
            x0,
            make_config(),
        )

        assert result[2][0] == pytest.approx(quadratic(x0))

    def test_accepts_box_bounds(self):
        bounds = (
            np.array([0.0]),
            np.array([1.0]),
        )

        result = _gradient_descent(
            lambda x: float((x[0] - 2.0)**2),
            np.array([0.5]),
            make_config(),
            bounds=bounds,
        )

        x = result[0]

        assert x[0] <= 1.0
        assert x[0] >= 0.0

    def test_accepts_custom_projection(self):
        projection = lambda x: np.maximum(x, 0.0)

        result = _gradient_descent(
            quadratic,
            np.array([2.0, -1.0]),
            make_config(),
            projection=projection,
        )

        assert np.all(result[0] >= 0.0)

    def test_returns_expected_tuple_structure(self):
        result = _gradient_descent(
            quadratic,
            np.array([1.0]),
            make_config(),
        )

        assert len(result) == 5
        assert isinstance(result[0], np.ndarray)
        assert isinstance(result[1], float)
        assert isinstance(result[2], list)
        assert isinstance(result[3], bool)
        assert isinstance(result[4], int)

    def test_detects_zero_gradient_at_minimum(self):
        result = _gradient_descent(
            quadratic,
            np.array([0.0, 0.0]),
            make_config(),
        )

        assert result[3] is True
        assert result[4] == 0
        assert result[1] == pytest.approx(0.0)

    def test_does_not_modify_initial_point(self):
        x0 = np.array([2.0, 3.0])
        original = x0.copy()

        _gradient_descent(
            quadratic,
            x0,
            make_config(),
        )

        np.testing.assert_array_equal(x0, original)


# Penalty method

class TestPenaltyMethod:

    def test_default_parameters(self):
        optimiser = PenaltyMethod(quadratic)

        assert optimiser.penalty == 10.0
        assert optimiser.penalty_growth == 10.0
        assert optimiser.inequality_constraints == ()
        assert optimiser.equality_constraints == ()

    def test_accepts_inequality_constraints(self):
        constraints = [lambda x: float(x[0] - 1.0)]

        optimiser = PenaltyMethod(
            quadratic,
            inequality_constraints=constraints,
        )

        assert len(optimiser.inequality_constraints) == 1

    def test_accepts_equality_constraints(self):
        constraints = [lambda x: float(x[0] - 1.0)]

        optimiser = PenaltyMethod(
            quadratic,
            equality_constraints=constraints,
        )

        assert len(optimiser.equality_constraints) == 1

    @pytest.mark.parametrize("penalty", [0.0, -1.0, np.nan, np.inf])
    def test_rejects_invalid_penalty(self, penalty):
        with pytest.raises(ValueError, match="penalty"):
            PenaltyMethod(quadratic, penalty=penalty)

    @pytest.mark.parametrize(
        "growth",
        [0.5, 1.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_penalty_growth(self, growth):
        with pytest.raises(ValueError, match="penalty_growth"):
            PenaltyMethod(quadratic, penalty_growth=growth)

    def test_rejects_non_callable_constraints(self):
        with pytest.raises(TypeError, match="callable"):
            PenaltyMethod(
                quadratic,
                inequality_constraints=[123],
            )

    def test_minimise_returns_result(self):
        optimiser = PenaltyMethod(
            quadratic,
            config=make_config(max_iterations=5),
        )

        result = optimiser.minimise(np.array([1.0]))

        assert isinstance(result, OptimisationResult)
        assert result.x.shape == (1,)
        assert np.isfinite(result.fun)
        assert result.iterations >= 1
        assert len(result.history) >= 1

    def test_result_contains_constraint_metadata(self):
        optimiser = PenaltyMethod(
            quadratic,
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([2.0]))

        assert "constraint_violation" in result.metadata
        assert "final_penalty" in result.metadata

    def test_rejects_invalid_initial_point(self):
        optimiser = PenaltyMethod(quadratic)

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([[1.0, 2.0]]))


# Barrier method

class TestBarrierMethod:

    def test_default_parameters(self):
        constraint = lambda x: float(x[0] - 1.0)

        optimiser = BarrierMethod(
            quadratic,
            [constraint],
        )

        assert optimiser.barrier_parameter == 1.0
        assert optimiser.barrier_reduction == 0.2
        assert len(optimiser.inequality_constraints) == 1

    @pytest.mark.parametrize(
        "barrier_parameter",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_barrier_parameter(self, barrier_parameter):
        with pytest.raises(ValueError, match="barrier_parameter"):
            BarrierMethod(
                quadratic,
                [lambda x: float(x[0] - 1.0)],
                barrier_parameter=barrier_parameter,
            )

    @pytest.mark.parametrize(
        "reduction",
        [0.0, -0.1, 1.0, 2.0, np.nan],
    )
    def test_rejects_invalid_barrier_reduction(self, reduction):
        with pytest.raises(ValueError, match="barrier_reduction"):
            BarrierMethod(
                quadratic,
                [lambda x: float(x[0] - 1.0)],
                barrier_reduction=reduction,
            )

    def test_requires_at_least_one_inequality(self):
        with pytest.raises(ValueError, match="At least one"):
            BarrierMethod(quadratic, [])

    def test_rejects_non_callable_constraint(self):
        with pytest.raises(TypeError, match="callable"):
            BarrierMethod(quadratic, [123])

    def test_requires_strictly_feasible_initial_point(self):
        optimiser = BarrierMethod(
            quadratic,
            [lambda x: float(x[0] - 1.0)],
        )

        with pytest.raises(ValueError, match="strictly feasible"):
            optimiser.minimise(np.array([1.0]))

    def test_rejects_infeasible_initial_point(self):
        optimiser = BarrierMethod(
            quadratic,
            [lambda x: float(x[0] - 1.0)],
        )

        with pytest.raises(ValueError, match="strictly feasible"):
            optimiser.minimise(np.array([2.0]))

    def test_accepts_strictly_feasible_initial_point(self):
        optimiser = BarrierMethod(
            quadratic,
            [lambda x: float(x[0] - 1.0)],
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert isinstance(result, OptimisationResult)
        assert np.isfinite(result.fun)
        assert result.x[0] < 1.0

    def test_result_contains_barrier_metadata(self):
        optimiser = BarrierMethod(
            quadratic,
            [lambda x: float(x[0] - 1.0)],
            config=make_config(max_iterations=2),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert "final_barrier_parameter" in result.metadata

    def test_solution_remains_strictly_feasible(self): 
        optimiser = BarrierMethod(
            lambda x: float((x[0] - 2.0) ** 2),
            [lambda x: float(x[0] - 1.0)],
            config=make_config(max_iterations=100),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert result.x[0] < 1.0
        assert np.isfinite(result.fun)


# Interior point method

class TestInteriorPointMethod:

    def test_initialises_through_barrier_method(self):
        constraint = lambda x: float(x[0] - 1.0)

        optimiser = InteriorPointMethod(
            quadratic,
            [constraint],
            initial_barrier=2.0,
            reduction=0.5,
        )

        assert isinstance(optimiser, BarrierMethod)
        assert optimiser.barrier_parameter == 2.0
        assert optimiser.barrier_reduction == 0.5

    def test_rejects_invalid_initial_barrier(self):
        with pytest.raises(ValueError):
            InteriorPointMethod(
                quadratic,
                [lambda x: float(x[0] - 1.0)],
                initial_barrier=0.0,
            )

    def test_rejects_invalid_reduction(self):
        with pytest.raises(ValueError):
            InteriorPointMethod(
                quadratic,
                [lambda x: float(x[0] - 1.0)],
                reduction=1.0,
            )

    def test_minimises_from_feasible_point(self):
        optimiser = InteriorPointMethod(
            quadratic,
            [lambda x: float(x[0] - 1.0)],
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert isinstance(result, OptimisationResult)
        assert result.x[0] < 1.0
        assert np.isfinite(result.fun)


# Augmented Lagrangian method

class TestAugmentedLagrangianMethod:

    def test_default_parameters(self):
        optimiser = AugmentedLagrangianMethod(quadratic)

        assert optimiser.penalty == 10.0
        assert optimiser.penalty_growth == 5.0
        assert optimiser.equality_constraints == ()
        assert optimiser.inequality_constraints == ()

    @pytest.mark.parametrize("penalty", [0.0, -1.0, np.nan, np.inf])
    def test_rejects_invalid_penalty(self, penalty):
        with pytest.raises(ValueError, match="penalty"):
            AugmentedLagrangianMethod(
                quadratic,
                penalty=penalty,
            )

    @pytest.mark.parametrize(
        "growth",
        [0.5, 1.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_penalty_growth(self, growth):
        with pytest.raises(ValueError, match="penalty_growth"):
            AugmentedLagrangianMethod(
                quadratic,
                penalty_growth=growth,
            )

    def test_accepts_equality_constraints(self):
        optimiser = AugmentedLagrangianMethod(
            quadratic,
            equality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
        )

        assert len(optimiser.equality_constraints) == 1

    def test_accepts_inequality_constraints(self):
        optimiser = AugmentedLagrangianMethod(
            quadratic,
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
        )

        assert len(optimiser.inequality_constraints) == 1

    def test_minimise_returns_result(self):
        optimiser = AugmentedLagrangianMethod(
            quadratic,
            equality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert isinstance(result, OptimisationResult)
        assert np.isfinite(result.fun)
        assert result.x.shape == (1,)

    def test_result_contains_multiplier_metadata(self):
        optimiser = AugmentedLagrangianMethod(
            quadratic,
            equality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            inequality_constraints=[
                lambda x: float(-x[0])
            ],
            config=make_config(max_iterations=2),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert "equality_multipliers" in result.metadata
        assert "inequality_multipliers" in result.metadata
        assert "constraint_violation" in result.metadata
        assert "final_penalty" in result.metadata

    def test_multiplier_shapes_match_constraint_counts(self):
        optimiser = AugmentedLagrangianMethod(
            quadratic,
            equality_constraints=[
                lambda x: float(x[0] - 1.0),
                lambda x: float(x[1] - 1.0),
            ],
            inequality_constraints=[
                lambda x: float(x[0] + x[1] - 3.0),
            ],
            config=make_config(max_iterations=2),
        )

        result = optimiser.minimise(np.array([0.5, 0.5]))

        assert result.metadata["equality_multipliers"].shape == (2,)
        assert result.metadata["inequality_multipliers"].shape == (1,)


# Projected gradient descent

class TestProjectedGradientDescent:

    def test_default_parameters(self):
        optimiser = ProjectedGradientDescent(quadratic)

        assert optimiser.bounds is None
        assert optimiser.projection is None

    def test_accepts_bounds(self):
        bounds = (
            np.array([-1.0, -1.0]),
            np.array([1.0, 1.0]),
        )

        optimiser = ProjectedGradientDescent(
            quadratic,
            bounds=bounds,
        )

        assert optimiser.bounds is bounds

    def test_accepts_custom_projection(self):
        projection = lambda x: np.maximum(x, 0.0)

        optimiser = ProjectedGradientDescent(
            quadratic,
            projection=projection,
        )

        assert optimiser.projection is projection

    def test_rejects_non_callable_projection(self):
        with pytest.raises(TypeError, match="projection"):
            ProjectedGradientDescent(
                quadratic,
                projection=123,
            )

    def test_minimises_unconstrained_quadratic(self):
        optimiser = ProjectedGradientDescent(
            quadratic,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([2.0, -3.0]))

        assert isinstance(result, OptimisationResult)
        assert result.fun < 1e-4
        assert np.linalg.norm(result.x) < 0.02

    def test_respects_box_bounds(self):
        bounds = (
            np.array([0.0]),
            np.array([1.0]),
        )

        optimiser = ProjectedGradientDescent(
            lambda x: float((x[0] - 2.0)**2),
            bounds=bounds,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert 0.0 <= result.x[0] <= 1.0
        assert result.x[0] == pytest.approx(1.0, abs=1e-3)

    def test_projects_initial_point_onto_bounds(self):
        optimiser = ProjectedGradientDescent(
            quadratic,
            bounds=(
                np.array([0.0]),
                np.array([1.0]),
            ),
            config=make_config(max_iterations=2),
        )

        result = optimiser.minimise(np.array([5.0]))

        assert 0.0 <= result.x[0] <= 1.0

    def test_custom_projection_keeps_point_nonnegative(self):
        optimiser = ProjectedGradientDescent(
            quadratic,
            projection=lambda x: np.maximum(x, 0.0),
            config=make_config(),
        )

        result = optimiser.minimise(np.array([2.0, -1.0]))

        assert np.all(result.x >= 0.0)

    def test_result_contains_history(self):
        optimiser = ProjectedGradientDescent(
            quadratic,
            config=make_config(max_iterations=5),
        )

        result = optimiser.minimise(np.array([1.0]))

        assert len(result.history) >= 1

    def test_rejects_invalid_bounds_dimension(self):
        optimiser = ProjectedGradientDescent(
            quadratic,
            bounds=(
                np.array([0.0]),
                np.array([1.0]),
            ),
        )

        with pytest.raises(ValueError, match="dimension"):
            optimiser.minimise(np.array([1.0, 2.0]))


# Active set method

class TestActiveSetMethod:

    def test_default_parameters(self):
        optimiser = ActiveSetMethod(quadratic)

        assert optimiser.active_tolerance == 1e-4
        assert optimiser.penalty == 100.0

    @pytest.mark.parametrize(
        "tolerance",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_active_tolerance(self, tolerance):
        with pytest.raises(ValueError, match="active_tolerance"):
            ActiveSetMethod(
                quadratic,
                active_tolerance=tolerance,
            )

    @pytest.mark.parametrize(
        "penalty",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_penalty(self, penalty):
        with pytest.raises(ValueError, match="penalty"):
            ActiveSetMethod(
                quadratic,
                penalty=penalty,
            )

    def test_accepts_constraint_functions(self):
        optimiser = ActiveSetMethod(
            quadratic,
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            equality_constraints=[
                lambda x: float(x[1])
            ],
        )

        assert len(optimiser.inequality_constraints) == 1
        assert len(optimiser.equality_constraints) == 1

    def test_minimise_returns_result(self):
        optimiser = ActiveSetMethod(
            quadratic,
            config=make_config(max_iterations=5),
        )

        result = optimiser.minimise(np.array([1.0]))

        assert isinstance(result, OptimisationResult)
        assert np.isfinite(result.fun)

    def test_result_contains_active_set_metadata(self):
        optimiser = ActiveSetMethod(
            quadratic,
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert "active_inequality_indices" in result.metadata
        assert "constraint_violation" in result.metadata

    def test_active_constraint_indices_are_correct(self):
        optimiser = ActiveSetMethod(
            quadratic,
            inequality_constraints=[
                lambda x: float(x[0]),
                lambda x: float(x[0] - 2.0),
            ],
            active_tolerance=0.1,
            config=make_config(max_iterations=2),
        )

        # Start at the origin; the first inequality is active.
        result = optimiser.minimise(np.array([0.0]))

        assert 0 in result.metadata["active_inequality_indices"]


# Lagrange multiplier method

class TestLagrangeMultiplierMethod:

    def test_requires_equality_constraint(self):
        with pytest.raises(ValueError, match="At least one"):
            LagrangeMultiplierMethod(
                quadratic,
                equality_constraints=[],
            )

    def test_accepts_equality_constraints(self):
        optimiser = LagrangeMultiplierMethod(
            quadratic,
            equality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
        )

        assert len(optimiser.equality_constraints) == 1

    @pytest.mark.parametrize(
        "penalty",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_penalty(self, penalty):
        with pytest.raises(ValueError, match="penalty"):
            LagrangeMultiplierMethod(
                quadratic,
                equality_constraints=[
                    lambda x: float(x[0] - 1.0)
                ],
                penalty=penalty,
            )

    def test_minimise_returns_augmented_lagrangian_result(self):
        optimiser = LagrangeMultiplierMethod(
            quadratic,
            equality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert isinstance(result, OptimisationResult)
        assert "equality_multipliers" in result.metadata
        assert "constraint_violation" in result.metadata


# KKT conditions

class TestKKTConditions:

    def test_unconstrained_stationary_point_satisfies_kkt(self):
        result = KKTConditions.evaluate(
            objective=quadratic,
            x=np.array([0.0, 0.0]),
        )

        assert result["satisfied"] is True
        assert result["stationarity_residual"] <= 1e-5
        assert result["primal_residual"] == pytest.approx(0.0)
        assert result["dual_residual"] == pytest.approx(0.0)
        assert result["complementarity_residual"] == pytest.approx(0.0)

    def test_kkt_for_active_inequality_constraint(self):
        # Minimise -x subject to x - 1 <= 0.
        # At x=1, lambda=1 gives stationarity: -1 + 1 = 0.
        result = KKTConditions.evaluate(
            objective=lambda x: float(-x[0]),
            x=np.array([1.0]),
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            inequality_multipliers=np.array([1.0]),
            tolerance=1e-4,
        )

        assert result["satisfied"] is True
        assert result["stationarity_residual"] <= 1e-4
        assert result["primal_residual"] <= 1e-4
        assert result["dual_residual"] <= 1e-4
        assert result["complementarity_residual"] <= 1e-4

    def test_kkt_with_equality_constraint(self):
        # Minimise x² subject to x - 1 = 0.
        # At x=1, lambda=-2 gives stationarity: 2 + (-2) = 0.
        result = KKTConditions.evaluate(
            objective=lambda x: float(x[0]**2),
            x=np.array([1.0]),
            equality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            equality_multipliers=np.array([-2.0]),
            tolerance=1e-4,
        )

        assert result["satisfied"] is True
        assert result["stationarity_residual"] <= 1e-4
        assert result["primal_residual"] <= 1e-4

    def test_detects_stationarity_violation(self):
        result = KKTConditions.evaluate(
            objective=lambda x: float(x[0]**2),
            x=np.array([2.0]),
        )

        assert result["satisfied"] is False
        assert result["stationarity_residual"] > 1e-5

    def test_detects_primal_inequality_violation(self):
        result = KKTConditions.evaluate(
            objective=quadratic,
            x=np.array([2.0]),
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
        )

        assert result["satisfied"] is False
        assert result["primal_residual"] == pytest.approx(1.0)

    def test_detects_primal_equality_violation(self):
        result = KKTConditions.evaluate(
            objective=quadratic,
            x=np.array([2.0]),
            equality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
        )

        assert result["satisfied"] is False
        assert result["primal_residual"] == pytest.approx(1.0)

    def test_detects_negative_inequality_multiplier(self):
        result = KKTConditions.evaluate(
            objective=quadratic,
            x=np.array([0.0]),
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            inequality_multipliers=np.array([-1.0]),
        )

        assert result["satisfied"] is False
        assert result["dual_residual"] == pytest.approx(1.0)

    def test_detects_complementarity_violation(self):
        result = KKTConditions.evaluate(
            objective=quadratic,
            x=np.array([0.0]),
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            inequality_multipliers=np.array([2.0]),
        )

        assert result["satisfied"] is False
        assert result["complementarity_residual"] > 0.0

    def test_defaults_multipliers_to_zero(self):
        result = KKTConditions.evaluate(
            objective=quadratic,
            x=np.array([0.0]),
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            equality_constraints=[
                lambda x: float(x[0])
            ],
        )

        np.testing.assert_array_equal(
            result["inequality_multipliers"],
            [0.0],
        )
        np.testing.assert_array_equal(
            result["equality_multipliers"],
            [0.0],
        )

    def test_returns_all_expected_fields(self):
        result = KKTConditions.evaluate(
            objective=quadratic,
            x=np.array([0.0]),
        )

        expected_keys = {
            "satisfied",
            "stationarity_residual",
            "primal_residual",
            "dual_residual",
            "complementarity_residual",
            "inequality_values",
            "equality_values",
            "inequality_multipliers",
            "equality_multipliers",
        }

        assert set(result) == expected_keys

    def test_rejects_wrong_inequality_multiplier_shape(self):
        with pytest.raises(ValueError, match="wrong shape"):
            KKTConditions.evaluate(
                objective=quadratic,
                x=np.array([0.0]),
                inequality_constraints=[
                    lambda x: float(x[0])
                ],
                inequality_multipliers=np.array([1.0, 2.0]),
            )

    def test_rejects_wrong_equality_multiplier_shape(self):
        with pytest.raises(ValueError, match="wrong shape"):
            KKTConditions.evaluate(
                objective=quadratic,
                x=np.array([0.0]),
                equality_constraints=[
                    lambda x: float(x[0])
                ],
                equality_multipliers=np.array([1.0, 2.0]),
            )

    def test_rejects_non_finite_multipliers(self):
        with pytest.raises(ValueError, match="finite"):
            KKTConditions.evaluate(
                objective=quadratic,
                x=np.array([0.0]),
                inequality_constraints=[
                    lambda x: float(x[0])
                ],
                inequality_multipliers=np.array([np.nan]),
            )

    def test_rejects_non_finite_equality_multipliers(self):
        with pytest.raises(ValueError, match="finite"):
            KKTConditions.evaluate(
                objective=quadratic,
                x=np.array([0.0]),
                equality_constraints=[
                    lambda x: float(x[0])
                ],
                equality_multipliers=np.array([np.inf]),
            )


# Sequential quadratic programming

class TestSequentialQuadraticProgramming:

    def test_default_penalty(self):
        optimiser = SequentialQuadraticProgramming(quadratic)

        assert optimiser.penalty == 10.0

    @pytest.mark.parametrize(
        "penalty",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_penalty(self, penalty):
        with pytest.raises(ValueError, match="penalty"):
            SequentialQuadraticProgramming(
                quadratic,
                penalty=penalty,
            )

    def test_accepts_constraint_functions(self):
        optimiser = SequentialQuadraticProgramming(
            quadratic,
            inequality_constraints=[
                lambda x: float(x[0] - 1.0)
            ],
            equality_constraints=[
                lambda x: float(x[1])
            ],
        )

        assert len(optimiser.inequality_constraints) == 1
        assert len(optimiser.equality_constraints) == 1

    def test_minimise_returns_result(self):
        optimiser = SequentialQuadraticProgramming(
            quadratic,
            config=make_config(max_iterations=5),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert isinstance(result, OptimisationResult)
        assert np.isfinite(result.fun)
        assert np.all(np.isfinite(result.x))

    def test_result_contains_hessian_metadata(self):
        optimiser = SequentialQuadraticProgramming(
            quadratic,
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        assert "constraint_violation" in result.metadata
        assert "approximate_hessian" in result.metadata

    def test_approximate_hessian_has_correct_shape(self):
        optimiser = SequentialQuadraticProgramming(
            quadratic,
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([1.0, 2.0, 3.0]))

        assert result.metadata["approximate_hessian"].shape == (3, 3)

    def test_approximate_hessian_is_symmetric(self):
        optimiser = SequentialQuadraticProgramming(
            quadratic,
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([1.0, 2.0]))

        hessian = result.metadata["approximate_hessian"]

        np.testing.assert_allclose(hessian, hessian.T)


# Linear programming

class TestLinearProgramming:

    def test_creates_linear_objective(self):
        optimiser = LinearProgramming(
            objective_coefficients=np.array([1.0, 2.0]),
            bounds=(
                np.array([0.0, 0.0]),
                np.array([5.0, 5.0]),
            ),
        )

        assert optimiser.objective(np.array([2.0, 3.0])) == pytest.approx(8.0)

    def test_stores_objective_coefficients(self):
        coefficients = np.array([1.0, 2.0])

        optimiser = LinearProgramming(
            objective_coefficients=coefficients,
            bounds=([-1.0, -1.0], [1.0, 1.0]),
        )

        np.testing.assert_array_equal(
            optimiser.coefficients,
            coefficients,
        )

    def test_accepts_no_additional_linear_constraints(self):
        optimiser = LinearProgramming(
            objective_coefficients=np.array([1.0, 2.0]),
            bounds=([-1.0, -1.0], [1.0, 1.0]),
        )

        assert optimiser.A_ub.shape == (0, 2)
        assert optimiser.b_ub.shape == (0,)

    def test_accepts_linear_inequality_constraints(self):
        optimiser = LinearProgramming(
            objective_coefficients=np.array([1.0, 1.0]),
            A_ub=np.array([[1.0, 1.0]]),
            b_ub=np.array([3.0]),
            bounds=([0.0, 0.0], [5.0, 5.0]),
        )

        np.testing.assert_array_equal(
            optimiser.A_ub,
            [[1.0, 1.0]],
        )
        np.testing.assert_array_equal(optimiser.b_ub, [3.0])

    def test_rejects_empty_objective_coefficients(self):
        with pytest.raises(ValueError, match="non-empty 1D"):
            LinearProgramming(
                objective_coefficients=np.array([]),
                bounds=([0.0], [1.0]),
            )

    def test_rejects_non_one_dimensional_coefficients(self):
        with pytest.raises(ValueError, match="non-empty 1D"):
            LinearProgramming(
                objective_coefficients=np.array([[1.0, 2.0]]),
                bounds=([0.0, 0.0], [1.0, 1.0]),
            )

    @pytest.mark.parametrize(
        "coefficients",
        [
            np.array([np.nan]),
            np.array([np.inf]),
        ],
    )
    def test_rejects_non_finite_coefficients(self, coefficients):
        with pytest.raises(ValueError, match="finite"):
            LinearProgramming(
                objective_coefficients=coefficients,
                bounds=([0.0], [1.0]),
            )

    def test_rejects_non_two_dimensional_constraint_matrix(self):
        with pytest.raises(ValueError, match="2D"):
            LinearProgramming(
                objective_coefficients=np.array([1.0, 2.0]),
                A_ub=np.array([1.0, 2.0]),
                b_ub=np.array([3.0]),
                bounds=([0.0, 0.0], [5.0, 5.0]),
            )

    def test_rejects_wrong_constraint_column_count(self):
        with pytest.raises(ValueError, match="columns"):
            LinearProgramming(
                objective_coefficients=np.array([1.0, 2.0]),
                A_ub=np.array([[1.0, 2.0, 3.0]]),
                b_ub=np.array([3.0]),
                bounds=([0.0, 0.0], [5.0, 5.0]),
            )

    def test_rejects_wrong_constraint_rhs_shape(self):
        with pytest.raises(ValueError, match="rows"):
            LinearProgramming(
                objective_coefficients=np.array([1.0, 2.0]),
                A_ub=np.array([[1.0, 1.0]]),
                b_ub=np.array([1.0, 2.0]),
                bounds=([0.0, 0.0], [5.0, 5.0]),
            )

    def test_requires_bounds(self):
        with pytest.raises(ValueError, match="Finite bounds"):
            LinearProgramming(
                objective_coefficients=np.array([1.0]),
            )

    def test_rejects_wrong_bound_dimension(self):
        with pytest.raises(ValueError, match="dimension"):
            LinearProgramming(
                objective_coefficients=np.array([1.0, 2.0]),
                bounds=([0.0], [1.0]),
            )

    def test_rejects_initial_point_on_bound(self):
        optimiser = LinearProgramming(
            objective_coefficients=np.array([1.0]),
            bounds=([0.0], [2.0]),
        )

        with pytest.raises(ValueError, match="strictly inside"):
            optimiser.minimise(np.array([0.0]))

    def test_rejects_initial_point_outside_bounds(self):
        optimiser = LinearProgramming(
            objective_coefficients=np.array([1.0]),
            bounds=([0.0], [2.0]),
        )

        with pytest.raises(ValueError, match="strictly inside"):
            optimiser.minimise(np.array([3.0]))

    def test_rejects_wrong_initial_point_dimension(self):
        optimiser = LinearProgramming(
            objective_coefficients=np.array([1.0]),
            bounds=([0.0], [2.0]),
        )

        with pytest.raises(ValueError, match="dimension"):
            optimiser.minimise(np.array([1.0, 1.0]))

    def test_minimise_returns_result_from_feasible_point(self):
        optimiser = LinearProgramming(
            objective_coefficients=np.array([1.0]),
            bounds=([0.0], [2.0]),
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([1.0]))

        assert isinstance(result, OptimisationResult)
        assert np.isfinite(result.fun)
        assert result.x.shape == (1,)

    def test_rejects_non_finite_constraint_matrix(self):
        with pytest.raises(ValueError, match="finite"):
            LinearProgramming(
                objective_coefficients=np.array([1.0, 2.0]),
                A_ub=np.array([[np.nan, 1.0]]),
                b_ub=np.array([3.0]),
                bounds=([0.0, 0.0], [5.0, 5.0]),
            )

    def test_rejects_non_finite_constraint_rhs(self):
        with pytest.raises(ValueError, match="finite"):
            LinearProgramming(
                objective_coefficients=np.array([1.0, 2.0]),
                A_ub=np.array([[1.0, 1.0]]),
                b_ub=np.array([np.inf]),
                bounds=([0.0, 0.0], [5.0, 5.0]),
            )


# Quadratic programming

class TestQuadraticProgramming:

    def test_creates_quadratic_objective(self):
        optimiser = QuadraticProgramming(
            Q=np.array([[2.0]]),
            c=np.array([3.0]),
            bounds=([-5.0], [5.0]),
        )

        assert optimiser.objective(np.array([2.0])) == pytest.approx(10.0)

    def test_stores_quadratic_parameters(self):
        Q = np.array([[2.0, 0.0], [0.0, 4.0]])
        c = np.array([1.0, 2.0])

        optimiser = QuadraticProgramming(
            Q=Q,
            c=c,
            bounds=([-5.0, -5.0], [5.0, 5.0]),
        )

        np.testing.assert_array_equal(optimiser.Q, Q)
        np.testing.assert_array_equal(optimiser.c, c)

    def test_accepts_positive_semidefinite_matrix(self):
        optimiser = QuadraticProgramming(
            Q=np.array([[1.0, 0.0], [0.0, 0.0]]),
            c=np.array([0.0, 0.0]),
            bounds=([-1.0, -1.0], [1.0, 1.0]),
        )

        assert optimiser.dimension == 2

    def test_accepts_positive_definite_matrix(self):
        optimiser = QuadraticProgramming(
            Q=np.eye(2),
            c=np.zeros(2),
            bounds=([-1.0, -1.0], [1.0, 1.0]),
        )

        assert optimiser.Q.shape == (2, 2)

    def test_rejects_non_square_matrix(self):
        with pytest.raises(ValueError, match="square"):
            QuadraticProgramming(
                Q=np.array([[1.0, 2.0]]),
                c=np.array([1.0, 2.0]),
                bounds=([-1.0, -1.0], [1.0, 1.0]),
            )

    def test_rejects_wrong_vector_dimension(self):
        with pytest.raises(ValueError, match="match"):
            QuadraticProgramming(
                Q=np.eye(2),
                c=np.array([1.0]),
                bounds=([-1.0, -1.0], [1.0, 1.0]),
            )

    def test_rejects_non_finite_matrix(self):
        with pytest.raises(ValueError, match="finite"):
            QuadraticProgramming(
                Q=np.array([[np.nan]]),
                c=np.array([1.0]),
                bounds=([-1.0], [1.0]),
            )

    def test_rejects_non_finite_vector(self):
        with pytest.raises(ValueError, match="finite"):
            QuadraticProgramming(
                Q=np.eye(1),
                c=np.array([np.inf]),
                bounds=([-1.0], [1.0]),
            )

    def test_rejects_non_symmetric_matrix(self):
        with pytest.raises(ValueError, match="symmetric"):
            QuadraticProgramming(
                Q=np.array([
                    [1.0, 2.0],
                    [0.0, 1.0],
                ]),
                c=np.zeros(2),
                bounds=([-1.0, -1.0], [1.0, 1.0]),
            )

    def test_rejects_indefinite_matrix(self):
        with pytest.raises(ValueError, match="positive semidefinite"):
            QuadraticProgramming(
                Q=np.array([
                    [1.0, 0.0],
                    [0.0, -1.0],
                ]),
                c=np.zeros(2),
                bounds=([-1.0, -1.0], [1.0, 1.0]),
            )

    def test_accepts_linear_inequality_constraints(self):
        optimiser = QuadraticProgramming(
            Q=np.eye(2),
            c=np.zeros(2),
            A_ub=np.array([[1.0, 1.0]]),
            b_ub=np.array([2.0]),
            bounds=([-5.0, -5.0], [5.0, 5.0]),
        )

        assert optimiser.A_ub.shape == (1, 2)

    def test_requires_bounds(self):
        with pytest.raises(ValueError, match="Finite bounds"):
            QuadraticProgramming(
                Q=np.eye(1),
                c=np.array([1.0]),
            )

    def test_rejects_initial_point_on_bound(self):
        optimiser = QuadraticProgramming(
            Q=np.eye(1),
            c=np.array([0.0]),
            bounds=([0.0], [2.0]),
        )

        with pytest.raises(ValueError, match="strictly inside"):
            optimiser.minimise(np.array([0.0]))

    def test_rejects_wrong_initial_point_dimension(self):
        optimiser = QuadraticProgramming(
            Q=np.eye(1),
            c=np.array([0.0]),
            bounds=([0.0], [2.0]),
        )

        with pytest.raises(ValueError, match="dimension"):
            optimiser.minimise(np.array([1.0, 1.0]))

    def test_minimise_returns_result_from_feasible_point(self):
        optimiser = QuadraticProgramming(
            Q=np.array([[2.0]]),
            c=np.array([-2.0]),
            bounds=([0.0], [2.0]),
            config=make_config(max_iterations=3),
        )

        result = optimiser.minimise(np.array([1.0]))

        assert isinstance(result, OptimisationResult)
        assert np.isfinite(result.fun)
        assert result.x.shape == (1,)

    def test_rejects_non_finite_constraint_matrix(self):
        with pytest.raises(ValueError, match="finite"):
            QuadraticProgramming(
                Q=np.eye(2),
                c=np.zeros(2),
                A_ub=np.array([[np.nan, 1.0]]),
                b_ub=np.array([3.0]),
                bounds=([-5.0, -5.0], [5.0, 5.0]),
            )

    def test_rejects_non_finite_constraint_rhs(self):
        with pytest.raises(ValueError, match="finite"):
            QuadraticProgramming(
                Q=np.eye(2),
                c=np.zeros(2),
                A_ub=np.array([[1.0, 1.0]]),
                b_ub=np.array([np.inf]),
                bounds=([-5.0, -5.0], [5.0, 5.0]),
            )

    def test_objective_uses_half_quadratic_convention(self):
        optimiser = QuadraticProgramming(
            Q=np.array([[2.0]]),
            c=np.array([3.0]),
            bounds=([-5.0], [5.0]),
        )

        # f(x) = 0.5 * x.T @ Q @ x + c.T @ x
        assert optimiser.objective(np.array([2.0])) == pytest.approx(10.0)

    
# Convex optimisation

class TestConvexOptimisation:

    def test_is_projected_gradient_descent_subclass(self):
        assert issubclass(ConvexOptimisation, ProjectedGradientDescent)

    def test_inherits_default_parameters(self):
        optimiser = ConvexOptimisation(quadratic)

        assert optimiser.bounds is None
        assert optimiser.projection is None

    def test_inherits_box_constraint_support(self):
        optimiser = ConvexOptimisation(
            lambda x: float((x[0] - 2.0)**2),
            bounds=(
                np.array([0.0]),
                np.array([1.0]),
            ),
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert 0.0 <= result.x[0] <= 1.0
        assert result.x[0] == pytest.approx(1.0, abs=1e-3)

    def test_inherits_custom_projection_support(self):
        optimiser = ConvexOptimisation(
            quadratic,
            projection=lambda x: np.maximum(x, 0.0),
            config=make_config(),
        )

        result = optimiser.minimise(np.array([2.0, -1.0]))

        assert np.all(result.x >= 0.0)


