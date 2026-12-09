
"""Tests for derivative-free optimisation algorithms."""

import numpy as np
import pytest

from montecarlo.optimisation.base import OptimisationConfig
from montecarlo.optimisation.derivative_free import (
    _validate_initial_point,
    _validate_bounds,
    _make_result,
    RandomSearch,
    GridSearch,
    NelderMead,
    SimulatedAnnealing,
    DifferentialEvolution,
    ParticleSwarmOptimisation,
    GeneticAlgorithm,
    PowellMethod,
    minimize_scalar_along_direction,
    PatternSearch,
    HookeJeeves,
    BayesianOptimisation,
    CMAES,
)


def sphere(x):
    """Simple objective with a known minimum at the origin."""
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def quadratic(x):
    """Quadratic objective with a minimum at [1, -2]."""
    x = np.asarray(x, dtype=float)
    return float((x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2)


def make_config(iterations=20, tolerance=1e-6, seed=42):
    return OptimisationConfig(
        max_iterations=iterations,
        tolerance=tolerance,
        seed=seed,
    )


def assert_valid_result(result, dimension):
    """Check the common structure of optimisation results."""
    assert result.x.shape == (dimension,)
    assert np.all(np.isfinite(result.x))
    assert np.isfinite(result.fun)
    assert result.iterations >= 0
    assert isinstance(result.converged, bool)
    assert isinstance(result.message, str)
    assert isinstance(result.history, list)
    assert all(np.isfinite(value) for value in result.history)


class TestValidateInitialPoint:

    def test_accepts_valid_array(self):
        x = np.array([1.0, 2.0])
        result = _validate_initial_point(x)

        np.testing.assert_array_equal(result, x)

    def test_returns_copy(self):
        x = np.array([1.0, 2.0])
        result = _validate_initial_point(x)

        result[0] = 99.0

        assert x[0] == 1.0

    def test_rejects_empty_array(self):
        with pytest.raises(ValueError):
            _validate_initial_point(np.array([]))

    @pytest.mark.parametrize(
        "x",
        [
            np.array([[1.0, 2.0]]),
            np.array([[1.0], [2.0]]),
        ],
    )
    def test_rejects_non_1d_array(self, x):
        with pytest.raises(ValueError):
            _validate_initial_point(x)

    @pytest.mark.parametrize(
        "x",
        [
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
        ],
    )
    def test_rejects_non_finite_values(self, x):
        with pytest.raises(ValueError):
            _validate_initial_point(x)


class TestValidateBounds:

    def test_accepts_vector_bounds(self):
        lower = np.array([-1.0, 0.0])
        upper = np.array([1.0, 2.0])

        result_lower, result_upper = _validate_bounds(
            (lower, upper),
            2,
        )

        np.testing.assert_array_equal(result_lower, lower)
        np.testing.assert_array_equal(result_upper, upper)

    def test_expands_scalar_bounds(self):
        lower, upper = _validate_bounds(
            (-1.0, 1.0),
            3,
        )

        np.testing.assert_array_equal(lower, [-1.0, -1.0, -1.0])
        np.testing.assert_array_equal(upper, [1.0, 1.0, 1.0])

    def test_rejects_mismatched_dimensions(self):
        with pytest.raises(ValueError):
            _validate_bounds(
                (np.array([-1.0]), np.array([1.0, 2.0])),
                2,
            )

    def test_rejects_non_finite_bounds(self):
        with pytest.raises(ValueError):
            _validate_bounds(
                (np.array([-np.inf]), np.array([1.0])),
                1,
            )

    def test_rejects_lower_bound_equal_to_upper(self):
        with pytest.raises(ValueError):
            _validate_bounds(
                (np.array([1.0]), np.array([1.0])),
                1,
            )

    def test_rejects_lower_bound_above_upper(self):
        with pytest.raises(ValueError):
            _validate_bounds(
                (np.array([2.0]), np.array([1.0])),
                1,
            )


class TestMakeResult:

    def test_creates_optimisation_result(self):
        result = _make_result(
            x=np.array([1.0, 2.0]),
            fun=5.0,
            iteration=10,
            converged=True,
            history=[10.0, 7.0, 5.0],
            message="Test completed.",
        )

        np.testing.assert_array_equal(result.x, [1.0, 2.0])
        assert result.fun == 5.0
        assert result.iterations == 10
        assert result.converged is True
        assert result.history == [10.0, 7.0, 5.0]
        assert result.message == "Test completed."

    def test_result_does_not_share_input_array(self):
        x = np.array([1.0, 2.0])

        result = _make_result(
            x,
            5.0,
            1,
            False,
            [],
            "Completed.",
        )

        result.x[0] = 99.0

        assert x[0] == 1.0


class TestRandomSearch:

    def test_returns_valid_result(self):
        optimiser = RandomSearch(
            sphere,
            bounds=([-2.0, -2.0], [2.0, 2.0]),
            config=make_config(iterations=20),
        )

        result = optimiser.minimise()

        assert_valid_result(result, 2)
        assert len(result.history) == 20
        assert result.iterations == 20
        assert result.converged is False

    def test_result_stays_within_bounds(self):
        optimiser = RandomSearch(
            sphere,
            bounds=([-1.0, -2.0], [1.0, 2.0]),
            config=make_config(),
        )

        result = optimiser.minimise()

        assert np.all(result.x >= [-1.0, -2.0])
        assert np.all(result.x <= [1.0, 2.0])

    def test_accepts_initial_point_to_define_dimension(self):
        optimiser = RandomSearch(
            sphere,
            bounds=([-1.0, -1.0], [1.0, 1.0]),
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert_valid_result(result, 2)

    def test_rejects_mismatched_bound_dimensions(self):
        optimiser = RandomSearch(
            sphere,
            bounds=([-1.0], [1.0, 2.0]),
            config=make_config(),
        )

        with pytest.raises(ValueError):
            optimiser.minimise()

    def test_seed_produces_repeatable_results(self):
        config = make_config(seed=123)

        first = RandomSearch(
            sphere,
            ([-1.0, -1.0], [1.0, 1.0]),
            config,
        ).minimise()

        second = RandomSearch(
            sphere,
            ([-1.0, -1.0], [1.0, 1.0]),
            config,
        ).minimise()

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun


class TestGridSearch:

    def test_finds_exact_grid_minimum(self):
        optimiser = GridSearch(
            sphere,
            bounds=([-1.0, -1.0], [1.0, 1.0]),
            points_per_dimension=3,
            config=make_config(),
        )

        result = optimiser.minimise()

        assert_valid_result(result, 2)
        np.testing.assert_array_equal(result.x, [0.0, 0.0])
        assert result.fun == 0.0

    def test_evaluates_expected_number_of_points(self):
        optimiser = GridSearch(
            sphere,
            bounds=([-1.0, -1.0], [1.0, 1.0]),
            points_per_dimension=4,
            config=make_config(),
        )

        result = optimiser.minimise()

        assert len(result.history) == 16
        assert result.iterations == 16

    @pytest.mark.parametrize(
        "points",
        [1, 0, -1, 2.5, True],
    )
    def test_rejects_invalid_points_per_dimension(self, points):
        with pytest.raises(ValueError):
            GridSearch(
                sphere,
                ([-1.0], [1.0]),
                points_per_dimension=points,
            )

    def test_rejects_mismatched_bounds(self):
        optimiser = GridSearch(
            sphere,
            ([-1.0], [1.0, 2.0]),
        )

        with pytest.raises(ValueError):
            optimiser.minimise()


class TestNelderMead:

    def test_returns_valid_result(self):
        optimiser = NelderMead(
            sphere,
            config=make_config(iterations=30),
        )

        result = optimiser.minimise(np.array([1.0, -1.0]))

        assert_valid_result(result, 2)

    def test_improves_initial_solution(self):
        optimiser = NelderMead(
            sphere,
            config=make_config(iterations=50),
        )

        initial = np.array([2.0, 2.0])
        result = optimiser.minimise(initial)

        assert result.fun <= sphere(initial)

    def test_rejects_invalid_initial_point(self):
        optimiser = NelderMead(sphere)

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([]))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"alpha": 0.0},
            {"alpha": -1.0},
            {"gamma": 1.0},
            {"gamma": 0.5},
            {"rho": 0.0},
            {"rho": 1.0},
            {"sigma": 0.0},
            {"sigma": 1.0},
        ],
    )
    def test_rejects_invalid_coefficients(self, kwargs):
        with pytest.raises(ValueError):
            NelderMead(sphere, **kwargs)


class TestSimulatedAnnealing:

    def test_returns_valid_result(self):
        optimiser = SimulatedAnnealing(
            sphere,
            config=make_config(iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert_valid_result(result, 2)
        assert len(result.history) >= 1

    def test_best_result_is_no_worse_than_initial_point(self):
        initial = np.array([1.0, 1.0])

        optimiser = SimulatedAnnealing(
            sphere,
            config=make_config(iterations=30),
        )

        result = optimiser.minimise(initial)

        assert result.fun <= sphere(initial)

    def test_seed_produces_repeatable_results(self):
        config = make_config(seed=123)

        first = SimulatedAnnealing(
            sphere,
            config=config,
        ).minimise(np.array([1.0, 1.0]))

        second = SimulatedAnnealing(
            sphere,
            config=config,
        ).minimise(np.array([1.0, 1.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun
        assert first.history == second.history

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"initial_temperature": 0.0},
            {"initial_temperature": -1.0},
            {"initial_temperature": np.inf},
            {"cooling_rate": 0.0},
            {"cooling_rate": 1.0},
            {"cooling_rate": 1.5},
            {"step_size": 0.0},
            {"step_size": -1.0},
            {"step_size": np.inf},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            SimulatedAnnealing(sphere, **kwargs)


class TestDifferentialEvolution:

    def test_returns_valid_result(self):
        optimiser = DifferentialEvolution(
            sphere,
            bounds=([-2.0, -2.0], [2.0, 2.0]),
            population_size=8,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise()

        assert_valid_result(result, 2)

    def test_result_stays_within_bounds(self):
        lower = np.array([-1.0, -2.0])
        upper = np.array([1.0, 2.0])

        optimiser = DifferentialEvolution(
            sphere,
            bounds=(lower, upper),
            population_size=8,
            config=make_config(),
        )

        result = optimiser.minimise()

        assert np.all(result.x >= lower)
        assert np.all(result.x <= upper)

    def test_accepts_valid_initial_point(self):
        optimiser = DifferentialEvolution(
            sphere,
            bounds=([-2.0, -2.0], [2.0, 2.0]),
            population_size=8,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert_valid_result(result, 2)
        assert result.fun <= 1e-12

    def test_rejects_initial_point_outside_bounds(self):
        optimiser = DifferentialEvolution(
            sphere,
            bounds=([-1.0], [1.0]),
            population_size=4,
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([2.0]))

    def test_rejects_wrong_initial_dimension(self):
        optimiser = DifferentialEvolution(
            sphere,
            bounds=([-1.0], [1.0]),
            population_size=4,
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([0.0, 0.0]))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"population_size": 3},
            {"mutation": 0.0},
            {"mutation": 2.1},
            {"crossover": -0.1},
            {"crossover": 1.1},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            DifferentialEvolution(
                sphere,
                ([-1.0], [1.0]),
                **kwargs,
            )


class TestParticleSwarmOptimisation:

    def test_returns_valid_result(self):
        optimiser = ParticleSwarmOptimisation(
            sphere,
            bounds=([-2.0, -2.0], [2.0, 2.0]),
            population_size=8,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise()

        assert_valid_result(result, 2)

    def test_result_stays_within_bounds(self):
        lower = np.array([-1.0, -2.0])
        upper = np.array([1.0, 2.0])

        optimiser = ParticleSwarmOptimisation(
            sphere,
            bounds=(lower, upper),
            population_size=8,
            config=make_config(),
        )

        result = optimiser.minimise()

        assert np.all(result.x >= lower)
        assert np.all(result.x <= upper)

    def test_accepts_valid_initial_point(self):
        optimiser = ParticleSwarmOptimisation(
            sphere,
            bounds=([-2.0], [2.0]),
            population_size=5,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.0]))

        assert_valid_result(result, 1)
        assert result.fun <= 1e-12

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"population_size": 1},
            {"inertia": -0.1},
            {"cognitive": -0.1},
            {"social": -0.1},
            {"inertia": np.inf},
            {"cognitive": np.nan},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            ParticleSwarmOptimisation(
                sphere,
                ([-1.0], [1.0]),
                **kwargs,
            )


class TestGeneticAlgorithm:

    def test_returns_valid_result(self):
        optimiser = GeneticAlgorithm(
            sphere,
            bounds=([-2.0, -2.0], [2.0, 2.0]),
            population_size=8,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise()

        assert_valid_result(result, 2)

    def test_result_stays_within_bounds(self):
        lower = np.array([-1.0, -2.0])
        upper = np.array([1.0, 2.0])

        optimiser = GeneticAlgorithm(
            sphere,
            bounds=(lower, upper),
            population_size=8,
            config=make_config(),
        )

        result = optimiser.minimise()

        assert np.all(result.x >= lower)
        assert np.all(result.x <= upper)

    def test_accepts_valid_initial_point(self):
        optimiser = GeneticAlgorithm(
            sphere,
            bounds=([-2.0], [2.0]),
            population_size=6,
            config=make_config(),
        )

        result = optimiser.minimise(np.array([0.0]))

        assert_valid_result(result, 1)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"population_size": 1},
            {"mutation_rate": -0.1},
            {"mutation_rate": 1.1},
            {"mutation_scale": -0.1},
            {"mutation_scale": np.inf},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            GeneticAlgorithm(
                sphere,
                ([-1.0], [1.0]),
                **kwargs,
            )


class TestMinimiseScalarAlongDirection:

    def test_finds_minimum_along_direction(self):
        objective = lambda x: float((x[0] - 0.25) ** 2)

        x = np.array([0.0])
        direction = np.array([1.0])

        result_x, result_value = minimize_scalar_along_direction(
            objective,
            x,
            direction,
        )

        assert result_x.shape == (1,)
        assert result_value < 1e-10
        assert abs(result_x[0] - 0.25) < 1e-4

    def test_returns_finite_result(self):
        result_x, result_value = minimize_scalar_along_direction(
            sphere,
            np.array([0.5, 0.5]),
            np.array([1.0, 0.0]),
        )

        assert np.all(np.isfinite(result_x))
        assert np.isfinite(result_value)

    def test_rejects_mismatched_direction_shape(self):
        with pytest.raises(ValueError):
            minimize_scalar_along_direction(
                sphere,
                np.array([1.0, 2.0]),
                np.array([1.0]),
            )

    def test_rejects_non_finite_direction(self):
        with pytest.raises(ValueError):
            minimize_scalar_along_direction(
                sphere,
                np.array([1.0]),
                np.array([np.nan]),
            )

    def test_rejects_zero_direction(self):
        with pytest.raises(ValueError):
            minimize_scalar_along_direction(
                sphere,
                np.array([1.0, 2.0]),
                np.array([0.0, 0.0]),
            )


class TestPowellMethod:

    def test_returns_valid_result(self):
        optimiser = PowellMethod(
            quadratic,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise(np.array([2.0, 2.0]))

        assert_valid_result(result, 2)

    def test_improves_initial_solution(self):
        initial = np.array([2.0, 2.0])

        optimiser = PowellMethod(
            quadratic,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise(initial)

        assert result.fun <= quadratic(initial)

    def test_handles_one_dimensional_problem(self):
        optimiser = PowellMethod(
            sphere,
            config=make_config(iterations=5),
        )

        result = optimiser.minimise(np.array([0.5]))

        assert_valid_result(result, 1)


class TestPatternSearch:

    def test_returns_valid_result(self):
        optimiser = PatternSearch(
            sphere,
            config=make_config(iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert_valid_result(result, 2)

    def test_improves_initial_solution(self):
        initial = np.array([1.0, 1.0])

        optimiser = PatternSearch(
            sphere,
            step_size=0.5,
            config=make_config(iterations=20),
        )

        result = optimiser.minimise(initial)

        assert result.fun <= sphere(initial)

    def test_history_is_non_increasing(self):
        optimiser = PatternSearch(
            sphere,
            config=make_config(iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert all(
            later <= earlier
            for earlier, later in zip(
                result.history,
                result.history[1:],
            )
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"step_size": 0.0},
            {"step_size": -1.0},
            {"step_size": np.inf},
            {"reduction": 0.0},
            {"reduction": 1.0},
            {"reduction": 1.5},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            PatternSearch(sphere, **kwargs)


class TestHookeJeeves:

    def test_returns_valid_result(self):
        optimiser = HookeJeeves(
            sphere,
            config=make_config(iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert_valid_result(result, 2)

    def test_improves_initial_solution(self):
        initial = np.array([1.0, 1.0])

        optimiser = HookeJeeves(
            sphere,
            config=make_config(iterations=20),
        )

        result = optimiser.minimise(initial)

        assert result.fun <= sphere(initial)

    def test_history_is_non_increasing(self):
        optimiser = HookeJeeves(
            sphere,
            config=make_config(iterations=20),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert all(
            later <= earlier
            for earlier, later in zip(
                result.history,
                result.history[1:],
            )
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"step_size": 0.0},
            {"step_size": -1.0},
            {"step_size": np.inf},
            {"reduction": 0.0},
            {"reduction": 1.0},
            {"reduction": 1.5},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            HookeJeeves(sphere, **kwargs)


class TestBayesianOptimisation:

    def make_optimiser(self, objective=sphere, iterations=3):
        return BayesianOptimisation(
            objective,
            bounds=([-2.0, -2.0], [2.0, 2.0]),
            initial_points=3,
            candidate_count=10,
            config=make_config(iterations=iterations),
        )

    def test_returns_valid_result(self):
        optimiser = self.make_optimiser()

        result = optimiser.minimise()

        assert_valid_result(result, 2)

    def test_history_includes_initial_and_new_evaluations(self):
        optimiser = self.make_optimiser(iterations=4)

        result = optimiser.minimise()

        assert len(result.history) == 3 + 4

    def test_accepts_valid_initial_point(self):
        optimiser = self.make_optimiser()

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert_valid_result(result, 2)
        assert result.fun <= 1e-12

    def test_rejects_initial_point_outside_bounds(self):
        optimiser = self.make_optimiser()

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([3.0, 0.0]))

    def test_rejects_wrong_initial_dimension(self):
        optimiser = self.make_optimiser()

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([0.0]))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"initial_points": 0},
            {"initial_points": -1},
            {"initial_points": 1.5},
            {"initial_points": True},
            {"candidate_count": 0},
            {"candidate_count": -1},
            {"candidate_count": 1.5},
            {"candidate_count": True},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            BayesianOptimisation(
                sphere,
                ([-1.0], [1.0]),
                **kwargs,
            )

    def test_matern_kernel_has_expected_shape(self):
        x1 = np.array([[0.0], [0.5], [1.0]])
        x2 = np.array([[0.25], [0.75]])

        kernel = BayesianOptimisation._matern_kernel(x1, x2)

        assert kernel.shape == (3, 2)
        assert np.all(np.isfinite(kernel))

    def test_matern_kernel_is_symmetric(self):
        points = np.array([
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
        ])

        kernel = BayesianOptimisation._matern_kernel(
            points,
            points,
        )

        np.testing.assert_allclose(kernel, kernel.T)
        np.testing.assert_allclose(np.diag(kernel), 1.0)

    def test_predict_returns_finite_mean_and_std(self):
        optimiser = self.make_optimiser()

        training_points = np.array([
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
        ])

        training_values = np.array([0.0, 1.0, 2.0])

        prediction_points = np.array([
            [0.25, 0.25],
            [0.75, 0.75],
        ])

        mean, std = optimiser._predict(
            training_points,
            training_values,
            prediction_points,
        )

        assert mean.shape == (2,)
        assert std.shape == (2,)
        assert np.all(np.isfinite(mean))
        assert np.all(np.isfinite(std))
        assert np.all(std >= 0.0)

    def test_predict_handles_constant_training_values(self):
        optimiser = self.make_optimiser()

        points = np.array([
            [0.0],
            [0.5],
            [1.0],
        ])

        values = np.array([3.0, 3.0, 3.0])

        mean, std = optimiser._predict(
            points,
            values,
            np.array([[0.25], [0.75]]),
        )

        np.testing.assert_allclose(mean, [3.0, 3.0])
        assert np.all(np.isfinite(std))


class TestCMAES:

    def test_returns_valid_result(self):
        optimiser = CMAES(
            sphere,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert_valid_result(result, 2)

    def test_best_result_is_no_worse_than_initial_point(self):
        initial = np.array([1.0, 1.0])

        optimiser = CMAES(
            sphere,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise(initial)

        assert result.fun <= sphere(initial)

    def test_handles_one_dimensional_problem(self):
        optimiser = CMAES(
            sphere,
            config=make_config(iterations=5),
        )

        result = optimiser.minimise(np.array([1.0]))

        assert_valid_result(result, 1)

    def test_seed_produces_repeatable_results(self):
        config = make_config(iterations=5, seed=123)

        first = CMAES(
            sphere,
            config=config,
        ).minimise(np.array([1.0, 1.0]))

        second = CMAES(
            sphere,
            config=config,
        ).minimise(np.array([1.0, 1.0]))

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)
        assert first.history == pytest.approx(second.history)

    def test_history_is_non_increasing(self):
        optimiser = CMAES(
            sphere,
            config=make_config(iterations=10),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert all(
            later <= earlier
            for earlier, later in zip(
                result.history,
                result.history[1:],
            )
        )

    def test_rejects_invalid_initial_point(self):
        optimiser = CMAES(sphere)

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([]))
