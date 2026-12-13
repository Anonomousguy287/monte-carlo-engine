
import numpy as np
import pytest

from montecarlo.optimisation.base import (
    OptimisationConfig,
    OptimisationResult,
)
from montecarlo.optimisation.derivative_free import (
    BayesianOptimisation,
    CMAES,
    DifferentialEvolution,
    GeneticAlgorithm,
    GridSearch,
    HookeJeeves,
    NelderMead,
    ParticleSwarmOptimisation,
    PatternSearch,
    PowellMethod,
    RandomSearch,
    SimulatedAnnealing,
    minimize_scalar_along_direction,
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


BOUNDS = (
    np.array([-5.0, -5.0]),
    np.array([5.0, 5.0]),
)


def make_config(
    max_iterations=200,
    tolerance=1e-6,
    seed=42,
    learning_rate=0.05,
):
    return OptimisationConfig(
        max_iterations=max_iterations,
        tolerance=tolerance,
        seed=seed,
        learning_rate=learning_rate,
    )


def assert_valid_result(result):
    assert isinstance(result, OptimisationResult)
    assert isinstance(result.x, np.ndarray)
    assert result.x.ndim == 1
    assert np.all(np.isfinite(result.x))
    assert np.isfinite(result.fun)
    assert isinstance(result.iterations, int)
    assert result.iterations >= 0
    assert isinstance(result.converged, bool)
    assert isinstance(result.message, str)
    assert isinstance(result.history, list)
    assert all(np.isfinite(value) for value in result.history)


def assert_within_bounds(x, bounds):
    lower, upper = bounds
    assert np.all(x >= np.asarray(lower))
    assert np.all(x <= np.asarray(upper))


# ============================================================
# Shared validation utilities
# ============================================================


class TestSharedUtilities:

    def test_validate_initial_point_is_copied(self):
        x = np.array([1.0, 2.0])

        result = RandomSearch(
            quadratic,
            BOUNDS,
            config=make_config(),
        ).minimise(x)

        assert_valid_result(result)
        np.testing.assert_array_equal(x, [1.0, 2.0])

    def test_rejects_invalid_initial_point(self):
        optimiser = NelderMead(quadratic)

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([np.nan]))

    def test_rejects_multidimensional_initial_point(self):
        optimiser = NelderMead(quadratic)

        with pytest.raises(ValueError):
            optimiser.minimise(
                np.array([[1.0, 2.0], [3.0, 4.0]])
            )

    def test_rejects_empty_initial_point(self):
        optimiser = NelderMead(quadratic)

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([]))

    @pytest.mark.parametrize(
        "bounds",
        [
            (
                np.array([-1.0, -1.0]),
                np.array([1.0]),
            ),
            (
                np.array([-1.0, -1.0]),
                np.array([np.nan, 1.0]),
            ),
            (
                np.array([1.0, 2.0]),
                np.array([0.0, 3.0]),
            ),
        ],
    )
    def test_rejects_invalid_bounds(self, bounds):
        optimiser = RandomSearch(
            quadratic,
            bounds,
            config=make_config(),
        )

        with pytest.raises(ValueError):
            optimiser.minimise()


# ============================================================
# Random Search
# ============================================================


class TestRandomSearch:

    def make_optimiser(self, seed=42):
        return RandomSearch(
            quadratic,
            BOUNDS,
            config=make_config(
                max_iterations=3000,
                seed=seed,
            ),
        )

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise()

        assert_valid_result(result)

    def test_returns_solution_within_bounds(self):
        result = self.make_optimiser().minimise()

        assert_within_bounds(result.x, BOUNDS)

    def test_finds_reasonably_good_solution(self):
        result = self.make_optimiser().minimise()

        assert result.fun < 0.1

    def test_reproducible_with_same_seed(self):
        first = self.make_optimiser(seed=123).minimise()
        second = self.make_optimiser(seed=123).minimise()

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)
        assert first.history == pytest.approx(second.history)

    def test_different_seeds_can_produce_different_results(self):
        first = self.make_optimiser(seed=123).minimise()
        second = self.make_optimiser(seed=456).minimise()

        assert not np.array_equal(first.x, second.x)

    def test_accepts_initial_point_for_dimension(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)
        assert_within_bounds(result.x, BOUNDS)

    def test_history_records_objective_evaluations(self):
        result = self.make_optimiser().minimise()

        assert len(result.history) == 3000

    def test_supports_scalar_bounds(self):
        optimiser = RandomSearch(
            quadratic,
            (-5.0, 5.0),
            config=make_config(max_iterations=100),
        )

        result = optimiser.minimise(np.array([1.0, 1.0]))

        assert_valid_result(result)


# ============================================================
# Grid Search
# ============================================================


class TestGridSearch:

    def make_optimiser(self, points=11):
        return GridSearch(
            quadratic,
            BOUNDS,
            points_per_dimension=points,
            config=make_config(),
        )

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise()

        assert_valid_result(result)

    def test_finds_global_minimum_on_grid(self):
        result = self.make_optimiser(points=11).minimise()

        assert result.fun == pytest.approx(0.0, abs=1e-10)
        np.testing.assert_allclose(result.x, [0.0, 0.0])

    def test_returns_solution_within_bounds(self):
        result = self.make_optimiser().minimise()

        assert_within_bounds(result.x, BOUNDS)

    def test_evaluates_expected_number_of_points(self):
        result = self.make_optimiser(points=5).minimise()

        assert len(result.history) == 25
        assert result.iterations == 25

    def test_supports_scalar_bounds(self):
        optimiser = GridSearch(
            quadratic,
            (-2.0, 2.0),
            points_per_dimension=5,
        )

        result = optimiser.minimise()

        assert_valid_result(result)
        assert result.fun == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "points",
        [0, 1, -1, 1.5, True],
    )
    def test_rejects_invalid_points_per_dimension(self, points):
        with pytest.raises(ValueError):
            GridSearch(
                quadratic,
                BOUNDS,
                points_per_dimension=points,
            )


# ============================================================
# Nelder-Mead
# ============================================================


class TestNelderMead:

    def make_optimiser(self, objective=quadratic):
        return NelderMead(
            objective,
            config=make_config(
                max_iterations=1000,
                tolerance=1e-8,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert_valid_result(result)
        assert result.fun < 1e-4

    def test_minimises_shifted_quadratic(self):
        result = self.make_optimiser(
            shifted_quadratic
        ).minimise(np.array([0.0, 0.0]))

        assert result.fun < 1e-4
        np.testing.assert_allclose(
            result.x,
            [2.0, 2.0],
            atol=1e-2,
        )

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_records_objective_history(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, 2.0])
        )

        assert len(result.history) > 0
        assert all(np.isfinite(result.history))

    def test_rejects_invalid_reflection_coefficient(self):
        with pytest.raises(ValueError):
            NelderMead(quadratic, alpha=0.0)

    def test_rejects_invalid_expansion_coefficient(self):
        with pytest.raises(ValueError):
            NelderMead(quadratic, gamma=1.0)

    def test_rejects_invalid_contraction_coefficient(self):
        with pytest.raises(ValueError):
            NelderMead(quadratic, rho=0.0)

    def test_rejects_invalid_shrink_coefficient(self):
        with pytest.raises(ValueError):
            NelderMead(quadratic, sigma=1.0)


# ============================================================
# Simulated Annealing
# ============================================================


class TestSimulatedAnnealing:

    def make_optimiser(self, seed=42):
        return SimulatedAnnealing(
            quadratic,
            initial_temperature=100.0,
            cooling_rate=0.95,
            step_size=0.2,
            config=make_config(
                max_iterations=2000,
                tolerance=1e-8,
                seed=seed,
            ),
        )

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -2.0])
        )

        assert_valid_result(result)

    def test_finds_reasonably_good_solution(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -2.0])
        )

        assert result.fun < 0.5

    def test_never_returns_worse_than_initial_solution(self):
        x0 = np.array([2.0, -2.0])

        result = self.make_optimiser().minimise(x0)

        assert result.fun <= quadratic(x0)

    def test_reproducible_with_same_seed(self):
        first = self.make_optimiser(seed=123).minimise(
            np.array([1.0, 1.0])
        )

        second = self.make_optimiser(seed=123).minimise(
            np.array([1.0, 1.0])
        )

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)
        assert first.history == pytest.approx(second.history)

    def test_history_is_recorded(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert len(result.history) >= 1
        assert all(np.isfinite(result.history))

    def test_rejects_invalid_initial_temperature(self):
        with pytest.raises(ValueError):
            SimulatedAnnealing(
                quadratic,
                initial_temperature=0.0,
            )

    def test_rejects_invalid_cooling_rate(self):
        with pytest.raises(ValueError):
            SimulatedAnnealing(
                quadratic,
                cooling_rate=1.0,
            )

    def test_rejects_invalid_step_size(self):
        with pytest.raises(ValueError):
            SimulatedAnnealing(
                quadratic,
                step_size=0.0,
            )


# ============================================================
# Differential Evolution
# ============================================================


class TestDifferentialEvolution:

    def make_optimiser(self, seed=42):
        return DifferentialEvolution(
            quadratic,
            BOUNDS,
            population_size=20,
            mutation=0.8,
            crossover=0.7,
            config=make_config(
                max_iterations=300,
                tolerance=1e-8,
                seed=seed,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise()

        assert_valid_result(result)
        assert result.fun < 0.1

    def test_returns_solution_within_bounds(self):
        result = self.make_optimiser().minimise()

        assert_within_bounds(result.x, BOUNDS)

    def test_accepts_initial_point(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_rejects_initial_point_outside_bounds(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(
                np.array([10.0, 10.0])
            )

    def test_rejects_wrong_initial_point_dimension(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(
                np.array([1.0])
            )

    def test_reproducible_with_same_seed(self):
        first = self.make_optimiser(seed=123).minimise()
        second = self.make_optimiser(seed=123).minimise()

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)

    def test_history_is_recorded(self):
        result = self.make_optimiser().minimise()

        assert len(result.history) > 0
        assert all(np.isfinite(result.history))

    def test_rejects_population_smaller_than_four(self):
        with pytest.raises(ValueError):
            DifferentialEvolution(
                quadratic,
                BOUNDS,
                population_size=3,
            )

    def test_rejects_invalid_mutation(self):
        with pytest.raises(ValueError):
            DifferentialEvolution(
                quadratic,
                BOUNDS,
                mutation=0.0,
            )

    def test_rejects_invalid_crossover(self):
        with pytest.raises(ValueError):
            DifferentialEvolution(
                quadratic,
                BOUNDS,
                crossover=1.5,
            )


# ============================================================
# Particle Swarm Optimisation
# ============================================================


class TestParticleSwarmOptimisation:

    def make_optimiser(self, seed=42):
        return ParticleSwarmOptimisation(
            quadratic,
            BOUNDS,
            population_size=30,
            inertia=0.7,
            cognitive=1.5,
            social=1.5,
            config=make_config(
                max_iterations=500,
                tolerance=1e-8,
                seed=seed,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise()

        assert_valid_result(result)
        assert result.fun < 0.1

    def test_returns_solution_within_bounds(self):
        result = self.make_optimiser().minimise()

        assert_within_bounds(result.x, BOUNDS)

    def test_accepts_initial_point(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_rejects_initial_point_outside_bounds(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(
                np.array([10.0, 10.0])
            )

    def test_reproducible_with_same_seed(self):
        first = self.make_optimiser(seed=123).minimise()
        second = self.make_optimiser(seed=123).minimise()

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)

    def test_history_is_non_increasing(self):
        result = self.make_optimiser().minimise()

        assert len(result.history) > 0
        assert np.all(np.diff(result.history) <= 1e-12)

    def test_rejects_population_smaller_than_two(self):
        with pytest.raises(ValueError):
            ParticleSwarmOptimisation(
                quadratic,
                BOUNDS,
                population_size=1,
            )

    def test_rejects_negative_coefficients(self):
        with pytest.raises(ValueError):
            ParticleSwarmOptimisation(
                quadratic,
                BOUNDS,
                inertia=-0.1,
            )

    def test_rejects_non_finite_coefficients(self):
        with pytest.raises(ValueError):
            ParticleSwarmOptimisation(
                quadratic,
                BOUNDS,
                cognitive=np.nan,
            )


# ============================================================
# Genetic Algorithm
# ============================================================


class TestGeneticAlgorithm:

    def make_optimiser(self, seed=42):
        return GeneticAlgorithm(
            quadratic,
            BOUNDS,
            population_size=30,
            mutation_rate=0.1,
            mutation_scale=0.1,
            config=make_config(
                max_iterations=300,
                tolerance=1e-10,
                seed=seed,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise()

        assert_valid_result(result)
        assert result.fun < 0.5

    def test_returns_solution_within_bounds(self):
        result = self.make_optimiser().minimise()

        assert_within_bounds(result.x, BOUNDS)

    def test_accepts_initial_point(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_rejects_initial_point_outside_bounds(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(
                np.array([10.0, 10.0])
            )

    def test_reproducible_with_same_seed(self):
        first = self.make_optimiser(seed=123).minimise()
        second = self.make_optimiser(seed=123).minimise()

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)

    def test_history_records_best_population_value(self):
        result = self.make_optimiser().minimise()

        assert len(result.history) > 0
        assert all(np.isfinite(result.history))

    def test_history_is_non_increasing(self):
        result = self.make_optimiser().minimise()

        assert np.all(np.diff(result.history) <= 1e-12)

    def test_rejects_population_smaller_than_two(self):
        with pytest.raises(ValueError):
            GeneticAlgorithm(
                quadratic,
                BOUNDS,
                population_size=1,
            )

    def test_rejects_invalid_mutation_rate(self):
        with pytest.raises(ValueError):
            GeneticAlgorithm(
                quadratic,
                BOUNDS,
                mutation_rate=1.5,
            )

    def test_rejects_negative_mutation_scale(self):
        with pytest.raises(ValueError):
            GeneticAlgorithm(
                quadratic,
                BOUNDS,
                mutation_scale=-0.1,
            )


# ============================================================
# Powell's Method
# ============================================================


class TestPowellMethod:

    def test_minimises_quadratic(self):
        optimiser = PowellMethod(
            quadratic,
            config=make_config(
                max_iterations=100,
                tolerance=1e-6,
            ),
        )

        result = optimiser.minimise(
            np.array([2.0, -3.0])
        )

        assert_valid_result(result)
        assert result.fun < 1e-3

    def test_minimises_shifted_quadratic(self):
        optimiser = PowellMethod(
            shifted_quadratic,
            config=make_config(
                max_iterations=100,
                tolerance=1e-6,
            ),
        )

        result = optimiser.minimise(
            np.array([0.0, 0.0])
        )

        assert result.fun < 1e-3

    def test_returns_valid_result(self):
        result = PowellMethod(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 1.0]))

        assert_valid_result(result)

    def test_records_history(self):
        result = PowellMethod(
            quadratic,
            config=make_config(),
        ).minimise(np.array([1.0, 1.0]))

        assert len(result.history) > 0
        assert all(np.isfinite(result.history))


# ============================================================
# Scalar line search
# ============================================================


class TestMinimiseScalarAlongDirection:

    def test_finds_minimum_along_direction(self):
        x = np.array([2.0, 0.0])
        direction = np.array([1.0, 0.0])

        result, value = minimize_scalar_along_direction(
            quadratic,
            x,
            direction,
        )

        assert value < quadratic(x)
        assert result[0] < x[0]

    def test_returns_point_with_matching_shape(self):
        x = np.array([1.0, 2.0])
        direction = np.array([1.0, 0.0])

        result, _ = minimize_scalar_along_direction(
            quadratic,
            x,
            direction,
        )

        assert result.shape == x.shape

    def test_rejects_wrong_direction_shape(self):
        with pytest.raises(ValueError):
            minimize_scalar_along_direction(
                quadratic,
                np.array([1.0, 2.0]),
                np.array([1.0]),
            )

    def test_rejects_non_finite_direction(self):
        with pytest.raises(ValueError):
            minimize_scalar_along_direction(
                quadratic,
                np.array([1.0]),
                np.array([np.nan]),
            )

    def test_rejects_zero_direction(self):
        with pytest.raises(ValueError):
            minimize_scalar_along_direction(
                quadratic,
                np.array([1.0, 2.0]),
                np.array([0.0, 0.0]),
            )


# ============================================================
# Pattern Search
# ============================================================


class TestPatternSearch:

    def make_optimiser(self):
        return PatternSearch(
            quadratic,
            step_size=1.0,
            reduction=0.5,
            config=make_config(
                max_iterations=200,
                tolerance=1e-5,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert_valid_result(result)
        assert result.fun < 1e-3

    def test_minimises_shifted_quadratic(self):
        optimiser = PatternSearch(
            shifted_quadratic,
            step_size=1.0,
            reduction=0.5,
            config=make_config(
                max_iterations=200,
                tolerance=1e-5,
            ),
        )

        result = optimiser.minimise(
            np.array([0.0, 0.0])
        )

        assert result.fun < 1e-3

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_history_is_non_increasing(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, 2.0])
        )

        assert np.all(np.diff(result.history) <= 1e-12)

    def test_rejects_invalid_step_size(self):
        with pytest.raises(ValueError):
            PatternSearch(quadratic, step_size=0.0)

    def test_rejects_invalid_reduction(self):
        with pytest.raises(ValueError):
            PatternSearch(quadratic, reduction=1.0)


# ============================================================
# Hooke-Jeeves Search
# ============================================================


class TestHookeJeeves:

    def make_optimiser(self):
        return HookeJeeves(
            quadratic,
            step_size=0.5,
            reduction=0.5,
            config=make_config(
                max_iterations=300,
                tolerance=1e-5,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert_valid_result(result)
        assert result.fun < 1e-3

    def test_minimises_shifted_quadratic(self):
        optimiser = HookeJeeves(
            shifted_quadratic,
            step_size=0.5,
            reduction=0.5,
            config=make_config(
                max_iterations=300,
                tolerance=1e-5,
            ),
        )

        result = optimiser.minimise(
            np.array([0.0, 0.0])
        )

        assert result.fun < 1e-3

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_history_is_non_increasing(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, 2.0])
        )

        assert np.all(np.diff(result.history) <= 1e-12)

    def test_rejects_invalid_step_size(self):
        with pytest.raises(ValueError):
            HookeJeeves(quadratic, step_size=0.0)

    def test_rejects_invalid_reduction(self):
        with pytest.raises(ValueError):
            HookeJeeves(quadratic, reduction=1.0)


# ============================================================
# Bayesian Optimisation
# ============================================================


class TestBayesianOptimisation:

    def make_optimiser(self, seed=42):
        return BayesianOptimisation(
            quadratic,
            BOUNDS,
            initial_points=5,
            candidate_count=500,
            config=make_config(
                max_iterations=30,
                tolerance=1e-8,
                seed=seed,
            ),
        )

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise()

        assert_valid_result(result)

    def test_returns_solution_within_bounds(self):
        result = self.make_optimiser().minimise()

        assert_within_bounds(result.x, BOUNDS)

    def test_does_not_return_worse_than_initial_samples(self):
        result = self.make_optimiser().minimise()

        initial = np.random.default_rng(42).uniform(
            BOUNDS[0],
            BOUNDS[1],
            size=(5, 2),
        )

        initial_values = [quadratic(point) for point in initial]

        assert result.fun <= min(initial_values) + 1e-10

    def test_accepts_initial_point(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_rejects_initial_point_outside_bounds(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(
                np.array([10.0, 10.0])
            )

    def test_rejects_wrong_initial_point_dimension(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(
                np.array([1.0])
            )

    def test_reproducible_with_same_seed(self):
        first = self.make_optimiser(seed=123).minimise()
        second = self.make_optimiser(seed=123).minimise()

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)
        assert first.history == pytest.approx(second.history)

    def test_records_initial_and_subsequent_evaluations(self):
        result = self.make_optimiser().minimise()

        assert len(result.history) == 5 + 30

    def test_matern_kernel_returns_expected_shape(self):
        x1 = np.array([[0.0, 0.0], [0.5, 0.5]])
        x2 = np.array([[0.25, 0.25]])

        result = BayesianOptimisation._matern_kernel(x1, x2)

        assert result.shape == (2, 1)
        assert np.all(np.isfinite(result))

    def test_matern_kernel_is_symmetric(self):
        points = np.array([
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
        ])

        result = BayesianOptimisation._matern_kernel(
            points,
            points,
        )

        np.testing.assert_allclose(result, result.T)
        np.testing.assert_allclose(np.diag(result), 1.0)

    def test_rejects_invalid_initial_points(self):
        with pytest.raises(ValueError):
            BayesianOptimisation(
                quadratic,
                BOUNDS,
                initial_points=0,
            )

    def test_rejects_invalid_candidate_count(self):
        with pytest.raises(ValueError):
            BayesianOptimisation(
                quadratic,
                BOUNDS,
                candidate_count=0,
            )


# ============================================================
# Covariance Matrix Adaptation Evolution Strategy
# ============================================================


class TestCMAES:

    def make_optimiser(self, seed=42):
        return CMAES(
            quadratic,
            config=make_config(
                max_iterations=300,
                tolerance=1e-8,
                seed=seed,
            ),
        )

    def test_minimises_quadratic(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert_valid_result(result)
        assert result.fun < 0.5

    def test_minimises_shifted_quadratic(self):
        optimiser = CMAES(
            shifted_quadratic,
            config=make_config(
                max_iterations=300,
                tolerance=1e-8,
                seed=42,
            ),
        )

        result = optimiser.minimise(
            np.array([0.0, 0.0])
        )

        assert result.fun < 0.5

    def test_returns_valid_result(self):
        result = self.make_optimiser().minimise(
            np.array([1.0, 1.0])
        )

        assert_valid_result(result)

    def test_never_returns_worse_than_initial_solution(self):
        x0 = np.array([2.0, -3.0])

        result = self.make_optimiser().minimise(x0)

        assert result.fun <= quadratic(x0)

    def test_reproducible_with_same_seed(self):
        first = self.make_optimiser(seed=123).minimise(
            np.array([1.0, 1.0])
        )

        second = self.make_optimiser(seed=123).minimise(
            np.array([1.0, 1.0])
        )

        np.testing.assert_allclose(first.x, second.x)
        assert first.fun == pytest.approx(second.fun)
        assert first.history == pytest.approx(second.history)

    def test_history_is_non_increasing(self):
        result = self.make_optimiser().minimise(
            np.array([2.0, -3.0])
        )

        assert np.all(np.diff(result.history) <= 1e-12)

    def test_rejects_invalid_initial_point(self):
        with pytest.raises(ValueError):
            self.make_optimiser().minimise(
                np.array([np.nan, 1.0])
            )


# ============================================================
# Cross-algorithm consistency
# ============================================================


class TestDerivativeFreeConsistency:

    def test_all_algorithms_return_valid_results(self):
        cases = [
            RandomSearch(
                quadratic,
                BOUNDS,
                config=make_config(max_iterations=100),
            ),
            GridSearch(
                quadratic,
                BOUNDS,
                points_per_dimension=5,
            ),
            NelderMead(
                quadratic,
                config=make_config(max_iterations=100),
            ),
            SimulatedAnnealing(
                quadratic,
                config=make_config(max_iterations=100),
            ),
            DifferentialEvolution(
                quadratic,
                BOUNDS,
                population_size=10,
                config=make_config(max_iterations=100),
            ),
            ParticleSwarmOptimisation(
                quadratic,
                BOUNDS,
                population_size=10,
                config=make_config(max_iterations=100),
            ),
            GeneticAlgorithm(
                quadratic,
                BOUNDS,
                population_size=10,
                config=make_config(max_iterations=100),
            ),
            PowellMethod(
                quadratic,
                config=make_config(max_iterations=100),
            ),
            PatternSearch(
                quadratic,
                config=make_config(max_iterations=100),
            ),
            HookeJeeves(
                quadratic,
                config=make_config(max_iterations=100),
            ),
            BayesianOptimisation(
                quadratic,
                BOUNDS,
                initial_points=3,
                candidate_count=100,
                config=make_config(max_iterations=5),
            ),
            CMAES(
                quadratic,
                config=make_config(max_iterations=100),
            ),
        ]

        for optimiser in cases:
            if isinstance(
                optimiser,
                (RandomSearch, GridSearch,
                 DifferentialEvolution, ParticleSwarmOptimisation,
                 GeneticAlgorithm, BayesianOptimisation),
            ):
                result = optimiser.minimise(
                    np.array([1.0, 1.0])
                )
            else:
                result = optimiser.minimise(
                    np.array([1.0, 1.0])
                )

            assert_valid_result(result)

    def test_optimisers_do_not_modify_initial_point(self):
        initial_points = [
            np.array([1.0, 2.0]),
            np.array([-2.0, 3.0]),
            np.array([0.5, -0.5]),
        ]

        for x0 in initial_points:
            original = x0.copy()

            NelderMead(
                quadratic,
                config=make_config(max_iterations=20),
            ).minimise(x0)

            np.testing.assert_array_equal(x0, original)
