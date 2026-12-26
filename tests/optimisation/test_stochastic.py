"""Tests for Stochastic algorithms."""

import numpy as np
import pytest

from montecarlo.optimisation.base import OptimisationConfig

from montecarlo.optimisation.stochastic import (
    BayesianOptimisationOfSimulation,
    NoisyEvolutionaryOptimisation,
    NoisyStochasticGradientDescent,
    OptimisationUnderUncertainty,
    ResponseSurfaceMethodology,
    RobustOptimisation,
    SampleAverageApproximation,
    SPSA,
    StochasticApproximation,
    VarianceReducedGradient,
    VarianceReducedStochasticGradientDescent,
    _common_random_number_gradient,
    _evaluate_samples,
    _evaluate_stochastic_objective,
    _mean_objective,
    _numerical_gradient,
    _validate_samples,
    compare_with_common_random_numbers,
    ranking_and_selection,
)


def quadratic_objective(x):
    return float(np.sum((x - 2.0) ** 2))


def stochastic_quadratic_objective(x, rng):
    noise = rng.normal(0.0, 0.01)
    return float(np.sum((x - 2.0) ** 2) + noise)


def scenario_objective(x, scenario):
    return float(np.sum((x - 2.0) ** 2) + scenario)


def scenario_generator(rng):
    return float(rng.normal(0.0, 0.1))


def make_config(
    learning_rate=0.05,
    max_iterations=100,
    tolerance=1e-6,
    seed=42,
):
    return OptimisationConfig(
        learning_rate=learning_rate,
        max_iterations=max_iterations,
        tolerance=tolerance,
        seed=seed,
    )


class TestValidateSamples:
    @pytest.mark.parametrize(
        "samples",
        [1, 2, 10, np.int64(5)],
    )
    def test_accepts_positive_integer_samples(self, samples):
        _validate_samples(samples)

    @pytest.mark.parametrize(
        "samples",
        [0, -1, 1.5, True, False, "5", None],
    )
    def test_rejects_invalid_samples(self, samples):
        with pytest.raises(ValueError):
            _validate_samples(samples)


class TestEvaluateStochasticObjective:
    def test_returns_finite_scalar(self):
        rng = np.random.default_rng(42)

        result = _evaluate_stochastic_objective(
            stochastic_quadratic_objective,
            np.array([1.0, 2.0]),
            rng,
        )

        assert np.isscalar(result)
        assert np.isfinite(result)

    @pytest.mark.parametrize(
        "objective",
        [
            lambda x, rng: np.nan,
            lambda x, rng: np.inf,
            lambda x, rng: -np.inf,
            lambda x, rng: np.array([1.0, 2.0]),
        ],
    )
    def test_rejects_non_finite_or_non_scalar_results(self, objective):
        rng = np.random.default_rng(42)

        with pytest.raises(FloatingPointError):
            _evaluate_stochastic_objective(
                objective,
                np.array([1.0]),
                rng,
            )


class TestEvaluateSamples:
    def test_returns_requested_number_of_samples(self):
        rng = np.random.default_rng(42)

        values = _evaluate_samples(
            stochastic_quadratic_objective,
            np.array([1.0, 2.0]),
            rng,
            20,
        )

        assert values.shape == (20,)
        assert np.all(np.isfinite(values))

    def test_is_reproducible_with_same_seed(self):
        x = np.array([1.0, 2.0])

        first = _evaluate_samples(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(123),
            10,
        )
        second = _evaluate_samples(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(123),
            10,
        )

        np.testing.assert_array_equal(first, second)

    def test_different_seeds_change_random_samples(self):
        x = np.array([1.0, 2.0])

        first = _evaluate_samples(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(123),
            10,
        )
        second = _evaluate_samples(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(456),
            10,
        )

        assert not np.array_equal(first, second)

    def test_rejects_non_finite_objective_values(self):
        def objective(x, rng):
            return np.nan

        with pytest.raises(FloatingPointError):
            _evaluate_samples(
                objective,
                np.array([1.0]),
                np.random.default_rng(42),
                3,
            )

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            _evaluate_samples(
                stochastic_quadratic_objective,
                np.array([1.0]),
                np.random.default_rng(42),
                0,
            )


class TestMeanObjective:
    def test_returns_sample_mean(self):
        result = _mean_objective(
            stochastic_quadratic_objective,
            np.array([1.0, 2.0]),
            np.random.default_rng(42),
            100,
        )

        assert np.isfinite(result)

    def test_is_reproducible(self):
        x = np.array([1.0, 2.0])

        first = _mean_objective(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(42),
            50,
        )
        second = _mean_objective(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(42),
            50,
        )

        assert first == second


class TestNumericalGradient:
    def test_computes_gradient_of_quadratic(self):
        x = np.array([1.0, 3.0])

        gradient = _numerical_gradient(
            quadratic_objective,
            x,
        )

        np.testing.assert_allclose(
            gradient,
            np.array([-2.0, 2.0]),
            atol=1e-5,
        )

    def test_returns_correct_shape(self):
        x = np.array([1.0, 2.0, 3.0])

        gradient = _numerical_gradient(
            quadratic_objective,
            x,
        )

        assert gradient.shape == x.shape

    @pytest.mark.parametrize(
        "step",
        [0.0, -0.1, np.nan, np.inf],
    )
    def test_rejects_invalid_step(self, step):
        with pytest.raises(ValueError):
            _numerical_gradient(
                quadratic_objective,
                np.array([1.0]),
                step=step,
            )

    def test_rejects_non_finite_initial_point(self):
        with pytest.raises(ValueError):
            _numerical_gradient(
                quadratic_objective,
                np.array([np.nan]),
            )

    def test_rejects_non_scalar_objective_result(self):
        def objective(x):
            return np.array([1.0, 2.0])

        with pytest.raises(FloatingPointError):
            _numerical_gradient(
                objective,
                np.array([1.0]),
            )

    def test_rejects_non_finite_objective_result(self):
        def objective(x):
            return np.nan

        with pytest.raises(FloatingPointError):
            _numerical_gradient(
                objective,
                np.array([1.0]),
            )


class TestCommonRandomNumberGradient:
    def test_computes_gradient(self):
        gradient = _common_random_number_gradient(
            stochastic_quadratic_objective,
            np.array([1.0, 3.0]),
            np.random.default_rng(42),
            100,
        )

        np.testing.assert_allclose(
            gradient,
            np.array([-2.0, 2.0]),
            atol=0.1,
        )

    def test_is_reproducible(self):
        x = np.array([1.0, 3.0])

        first = _common_random_number_gradient(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(42),
            50,
        )
        second = _common_random_number_gradient(
            stochastic_quadratic_objective,
            x,
            np.random.default_rng(42),
            50,
        )

        np.testing.assert_array_equal(first, second)

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            _common_random_number_gradient(
                stochastic_quadratic_objective,
                np.array([1.0]),
                np.random.default_rng(42),
                0,
            )

    def test_rejects_invalid_step(self):
        with pytest.raises(ValueError):
            _common_random_number_gradient(
                stochastic_quadratic_objective,
                np.array([1.0]),
                np.random.default_rng(42),
                10,
                step=0.0,
            )

    def test_rejects_invalid_point(self):
        with pytest.raises(ValueError):
            _common_random_number_gradient(
                stochastic_quadratic_objective,
                np.array([np.inf]),
                np.random.default_rng(42),
                10,
            )


class TestStochasticApproximation:
    def test_runs_and_returns_result(self):
        optimiser = StochasticApproximation(
            stochastic_quadratic_objective,
            make_config(max_iterations=50),
            samples_per_iteration=20,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0

    def test_result_has_expected_dimension(self):
        optimiser = StochasticApproximation(
            stochastic_quadratic_objective,
            make_config(max_iterations=10),
            samples_per_iteration=10,
        )

        result = optimiser.minimise(
            np.array([0.0, 0.0, 0.0])
        )

        assert result.x.shape == (3,)

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=20, seed=123)

        first = StochasticApproximation(
            stochastic_quadratic_objective,
            config,
            samples_per_iteration=10,
        ).minimise(np.array([0.0, 0.0]))

        second = StochasticApproximation(
            stochastic_quadratic_objective,
            config,
            samples_per_iteration=10,
        ).minimise(np.array([0.0, 0.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            StochasticApproximation(
                stochastic_quadratic_objective,
                make_config(),
                samples_per_iteration=0,
            )

    @pytest.mark.parametrize(
        "decay",
        [0.0, 0.5, 1.1, np.nan, np.inf],
    )
    def test_rejects_invalid_decay(self, decay):
        with pytest.raises(ValueError):
            StochasticApproximation(
                stochastic_quadratic_objective,
                make_config(),
                decay=decay,
            )


class TestSPSA:
    def test_runs_and_returns_result(self):
        optimiser = SPSA(
            stochastic_quadratic_objective,
            make_config(max_iterations=50),
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=20, seed=123)

        first = SPSA(
            stochastic_quadratic_objective,
            config,
        ).minimise(np.array([0.0, 0.0]))

        second = SPSA(
            stochastic_quadratic_objective,
            config,
        ).minimise(np.array([0.0, 0.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"a": 0.0},
            {"a": -1.0},
            {"c": 0.0},
            {"c": -1.0},
            {"alpha": 0.0},
            {"alpha": -1.0},
            {"gamma": 0.0},
            {"gamma": -1.0},
            {"stability_constant": -1.0},
            {"a": np.nan},
            {"c": np.inf},
            {"alpha": np.nan},
            {"gamma": np.inf},
            {"stability_constant": np.nan},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            SPSA(
                stochastic_quadratic_objective,
                make_config(),
                **kwargs,
            )

    def test_rejects_non_finite_initial_point(self):
        optimiser = SPSA(
            stochastic_quadratic_objective,
            make_config(max_iterations=5),
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([np.nan]))


class TestNoisyStochasticGradientDescent:
    def test_runs_and_returns_result(self):
        optimiser = NoisyStochasticGradientDescent(
            stochastic_quadratic_objective,
            make_config(max_iterations=50),
            samples_per_gradient=20,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=20, seed=123)

        first = NoisyStochasticGradientDescent(
            stochastic_quadratic_objective,
            config,
            samples_per_gradient=10,
        ).minimise(np.array([0.0, 0.0]))

        second = NoisyStochasticGradientDescent(
            stochastic_quadratic_objective,
            config,
            samples_per_gradient=10,
        ).minimise(np.array([0.0, 0.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            NoisyStochasticGradientDescent(
                stochastic_quadratic_objective,
                make_config(),
                samples_per_gradient=0,
            )

    @pytest.mark.parametrize(
        "step",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_gradient_step(self, step):
        with pytest.raises(ValueError):
            NoisyStochasticGradientDescent(
                stochastic_quadratic_objective,
                make_config(),
                gradient_step=step,
            )


class TestSampleAverageApproximation:
    def test_runs_and_returns_result(self):
        optimiser = SampleAverageApproximation(
            stochastic_quadratic_objective,
            make_config(max_iterations=30),
            sample_count=20,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0
        assert result.metadata["sample_count"] == 20
        assert len(result.metadata["scenario_seeds"]) == 20

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=20, seed=123)

        first = SampleAverageApproximation(
            stochastic_quadratic_objective,
            config,
            sample_count=10,
        ).minimise(np.array([0.0, 0.0]))

        second = SampleAverageApproximation(
            stochastic_quadratic_objective,
            config,
            sample_count=10,
        ).minimise(np.array([0.0, 0.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            SampleAverageApproximation(
                stochastic_quadratic_objective,
                make_config(),
                sample_count=0,
            )

    @pytest.mark.parametrize(
        "step",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_finite_difference_step(self, step):
        with pytest.raises(ValueError):
            SampleAverageApproximation(
                stochastic_quadratic_objective,
                make_config(),
                finite_difference_step=step,
            )


class TestRankingAndSelection:
    def test_selects_candidate_with_lowest_mean(self):
        candidates = [
            np.array([0.0]),
            np.array([2.0]),
            np.array([4.0]),
        ]

        result = ranking_and_selection(
            candidates,
            stochastic_quadratic_objective,
            samples_per_candidate=100,
            seed=42,
        )

        assert result["best_candidate_index"] == 1
        np.testing.assert_array_equal(
            result["best_candidate"],
            np.array([2.0]),
        )
        assert result["estimated_mean"] == result["means"][1]

    def test_returns_statistics_for_all_candidates(self):
        candidates = [
            np.array([0.0]),
            np.array([2.0]),
            np.array([4.0]),
        ]

        result = ranking_and_selection(
            candidates,
            stochastic_quadratic_objective,
            samples_per_candidate=10,
            seed=42,
        )

        assert len(result["means"]) == 3
        assert len(result["standard_deviations"]) == 3
        assert len(result["samples"]) == 3
        assert all(len(values) == 10 for values in result["samples"])

    def test_is_reproducible(self):
        candidates = [
            np.array([0.0]),
            np.array([2.0]),
            np.array([4.0]),
        ]

        first = ranking_and_selection(
            candidates,
            stochastic_quadratic_objective,
            samples_per_candidate=30,
            seed=42,
        )
        second = ranking_and_selection(
            candidates,
            stochastic_quadratic_objective,
            samples_per_candidate=30,
            seed=42,
        )

        assert first["best_candidate_index"] == second["best_candidate_index"]
        np.testing.assert_array_equal(first["means"], second["means"])

    def test_rejects_empty_candidates(self):
        with pytest.raises(ValueError):
            ranking_and_selection(
                [],
                stochastic_quadratic_objective,
            )

    def test_rejects_candidates_with_different_dimensions(self):
        candidates = [
            np.array([1.0]),
            np.array([1.0, 2.0]),
        ]

        with pytest.raises(ValueError):
            ranking_and_selection(
                candidates,
                stochastic_quadratic_objective,
            )

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            ranking_and_selection(
                [np.array([1.0])],
                stochastic_quadratic_objective,
                samples_per_candidate=0,
            )


class TestResponseSurfaceMethodology:
    def test_fits_quadratic_response_surface(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-2.0, 2.0, size=(100, 2))

        y = (
            3.0
            + 2.0 * X[:, 0]
            - X[:, 1]
            + 0.5 * X[:, 0] ** 2
            + 2.0 * X[:, 1] ** 2
            + X[:, 0] * X[:, 1]
        )

        model = ResponseSurfaceMethodology()
        fitted_model = model.fit(X, y)

        assert fitted_model is model

        predictions = model.predict(X)

        np.testing.assert_allclose(
            predictions,
            y,
            atol=1e-8,
        )

    def test_predicts_single_sample(self):
        X = np.array([
            [-1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [1.0, 1.0],
            [-1.0, -1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
        ])
        y = np.sum(X**2, axis=1)

        model = ResponseSurfaceMethodology()
        model.fit(X, y)

        prediction = model.predict(np.array([0.5, 0.5]))

        assert prediction.shape == (1,)
        assert np.isfinite(prediction[0])

    def test_rejects_prediction_before_fitting(self):
        model = ResponseSurfaceMethodology()

        with pytest.raises(RuntimeError):
            model.predict(np.array([[1.0, 2.0]]))

    def test_rejects_mismatched_target_length(self):
        model = ResponseSurfaceMethodology()

        X = np.array([
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ])
        y = np.array([1.0, 2.0])

        with pytest.raises(ValueError):
            model.fit(X, y)

    def test_rejects_non_finite_training_data(self):
        model = ResponseSurfaceMethodology()

        X = np.array([
            [0.0, 0.0],
            [1.0, np.nan],
            [2.0, 2.0],
        ])
        y = np.array([1.0, 2.0, 3.0])

        with pytest.raises(ValueError):
            model.fit(X, y)

    def test_rejects_prediction_with_wrong_dimension(self):
        X = np.array([
            [-1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [1.0, 1.0],
            [-1.0, -1.0],
        ])
        y = np.sum(X**2, axis=1)

        model = ResponseSurfaceMethodology()
        model.fit(X, y)

        with pytest.raises(ValueError):
            model.predict(np.array([[1.0, 2.0, 3.0]]))


class TestNoisyEvolutionaryOptimisation:
    def test_runs_and_returns_result(self):
        optimiser = NoisyEvolutionaryOptimisation(
            stochastic_quadratic_objective,
            make_config(max_iterations=20),
            population_size=20,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0
        assert result.metadata["population_size"] == 20

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=10, seed=123)

        first = NoisyEvolutionaryOptimisation(
            stochastic_quadratic_objective,
            config,
            population_size=10,
        ).minimise(np.array([0.0, 0.0]))

        second = NoisyEvolutionaryOptimisation(
            stochastic_quadratic_objective,
            config,
            population_size=10,
        ).minimise(np.array([0.0, 0.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun

    @pytest.mark.parametrize(
        "population_size",
        [0, 1, -1, 2.5, True],
    )
    def test_rejects_invalid_population_size(self, population_size):
        with pytest.raises(ValueError):
            NoisyEvolutionaryOptimisation(
                stochastic_quadratic_objective,
                make_config(),
                population_size=population_size,
            )

    @pytest.mark.parametrize(
        "elite_fraction",
        [0.0, 1.0, -0.1, 1.1, np.nan, np.inf],
    )
    def test_rejects_invalid_elite_fraction(self, elite_fraction):
        with pytest.raises(ValueError):
            NoisyEvolutionaryOptimisation(
                stochastic_quadratic_objective,
                make_config(),
                elite_fraction=elite_fraction,
            )

    @pytest.mark.parametrize(
        "mutation_scale",
        [0.0, -0.1, np.nan, np.inf],
    )
    def test_rejects_invalid_mutation_scale(self, mutation_scale):
        with pytest.raises(ValueError):
            NoisyEvolutionaryOptimisation(
                stochastic_quadratic_objective,
                make_config(),
                mutation_scale=mutation_scale,
            )

    def test_rejects_invalid_samples_per_candidate(self):
        with pytest.raises(ValueError):
            NoisyEvolutionaryOptimisation(
                stochastic_quadratic_objective,
                make_config(),
                samples_per_candidate=0,
            )


class TestCompareWithCommonRandomNumbers:
    def test_returns_comparison_statistics(self):
        candidate_a = np.array([1.0, 2.0])
        candidate_b = np.array([2.0, 2.0])

        result = compare_with_common_random_numbers(
            stochastic_quadratic_objective,
            candidate_a,
            candidate_b,
            samples=100,
            seed=42,
        )

        assert np.isfinite(result["mean_a"])
        assert np.isfinite(result["mean_b"])
        assert np.isfinite(result["mean_difference"])
        assert np.isfinite(result["difference_standard_deviation"])
        assert result["samples"] == 100

    def test_same_candidate_has_zero_difference(self):
        candidate = np.array([1.0, 2.0])

        result = compare_with_common_random_numbers(
            stochastic_quadratic_objective,
            candidate,
            candidate.copy(),
            samples=50,
            seed=42,
        )

        assert result["mean_difference"] == pytest.approx(0.0)
        assert result["difference_standard_deviation"] == pytest.approx(0.0)

    def test_is_reproducible(self):
        candidate_a = np.array([1.0, 2.0])
        candidate_b = np.array([2.0, 2.0])

        first = compare_with_common_random_numbers(
            stochastic_quadratic_objective,
            candidate_a,
            candidate_b,
            samples=20,
            seed=42,
        )
        second = compare_with_common_random_numbers(
            stochastic_quadratic_objective,
            candidate_a,
            candidate_b,
            samples=20,
            seed=42,
        )

        assert first == second

    def test_rejects_mismatched_candidate_dimensions(self):
        with pytest.raises(ValueError):
            compare_with_common_random_numbers(
                stochastic_quadratic_objective,
                np.array([1.0]),
                np.array([1.0, 2.0]),
            )

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            compare_with_common_random_numbers(
                stochastic_quadratic_objective,
                np.array([1.0]),
                np.array([2.0]),
                samples=0,
            )


class TestVarianceReducedGradient:
    def test_estimates_control_variate_gradient(self):
        current_gradient = np.array([4.0, 6.0])
        reference_gradient = np.array([1.0, 2.0])
        reference_gradient_at_current = np.array([2.0, 3.0])

        result = VarianceReducedGradient.estimate(
            current_gradient,
            reference_gradient,
            reference_gradient_at_current,
        )

        np.testing.assert_allclose(
            result,
            np.array([3.0, 5.0]),
        )

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError):
            VarianceReducedGradient.estimate(
                np.array([1.0, 2.0]),
                np.array([1.0, 2.0, 3.0]),
                np.array([1.0, 2.0]),
            )

    def test_rejects_non_finite_gradient_values(self):
        with pytest.raises(ValueError):
            VarianceReducedGradient.estimate(
                np.array([1.0, np.nan]),
                np.array([1.0, 2.0]),
                np.array([1.0, 2.0]),
            )


class TestRobustOptimisation:
    def test_evaluate_risk_returns_statistics(self):
        optimiser = RobustOptimisation(
            stochastic_quadratic_objective,
            make_config(),
            samples=20,
            risk_weight=0.5,
        )

        result = optimiser.evaluate_risk(np.array([1.0, 2.0]))

        assert np.isfinite(result["mean"])
        assert np.isfinite(result["standard_deviation"])
        assert np.isfinite(result["risk_adjusted_value"])
        assert result["standard_deviation"] >= 0.0

    def test_risk_adjusted_value_includes_variability_penalty(self):
        optimiser = RobustOptimisation(
            stochastic_quadratic_objective,
            make_config(),
            samples=20,
            risk_weight=0.5,
        )

        result = optimiser.evaluate_risk(np.array([1.0, 2.0]))

        assert result["risk_adjusted_value"] == pytest.approx(
            result["mean"]
            + 0.5 * result["standard_deviation"]
        )

    def test_runs_and_returns_result(self):
        optimiser = RobustOptimisation(
            stochastic_quadratic_objective,
            make_config(max_iterations=20),
            samples=20,
            risk_weight=0.5,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0

    def test_rejects_negative_risk_weight(self):
        with pytest.raises(ValueError):
            RobustOptimisation(
                stochastic_quadratic_objective,
                make_config(),
                risk_weight=-0.1,
            )

    def test_rejects_non_finite_risk_weight(self):
        with pytest.raises(ValueError):
            RobustOptimisation(
                stochastic_quadratic_objective,
                make_config(),
                risk_weight=np.nan,
            )

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            RobustOptimisation(
                stochastic_quadratic_objective,
                make_config(),
                samples=0,
            )


class TestOptimisationUnderUncertainty:
    def test_evaluates_scenarios(self):
        optimiser = OptimisationUnderUncertainty(
            scenario_objective,
            scenario_generator,
            make_config(),
            scenario_count=10,
            risk_weight=0.5,
        )

        result = optimiser.evaluate_scenarios(
            np.array([1.0, 2.0]),
            [0.0, 0.1, -0.1],
        )

        assert np.isfinite(result["mean"])
        assert np.isfinite(result["standard_deviation"])
        assert np.isfinite(result["risk_adjusted_value"])

    def test_single_scenario_has_zero_standard_deviation(self):
        optimiser = OptimisationUnderUncertainty(
            scenario_objective,
            scenario_generator,
            make_config(),
        )

        result = optimiser.evaluate_scenarios(
            np.array([1.0, 2.0]),
            [0.25],
        )

        assert result["standard_deviation"] == 0.0

    def test_rejects_empty_scenarios(self):
        optimiser = OptimisationUnderUncertainty(
            scenario_objective,
            scenario_generator,
            make_config(),
        )

        with pytest.raises(ValueError):
            optimiser.evaluate_scenarios(
                np.array([1.0, 2.0]),
                [],
            )

    def test_rejects_non_finite_scenario_objective(self):
        def invalid_objective(x, scenario):
            return np.nan

        optimiser = OptimisationUnderUncertainty(
            invalid_objective,
            scenario_generator,
            make_config(),
        )

        with pytest.raises(FloatingPointError):
            optimiser.evaluate_scenarios(
                np.array([1.0]),
                [0.0],
            )

    def test_runs_and_returns_result(self):
        optimiser = OptimisationUnderUncertainty(
            scenario_objective,
            scenario_generator,
            make_config(max_iterations=20),
            scenario_count=20,
            risk_weight=0.5,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0
        assert result.metadata["scenario_count"] == 20

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=10, seed=123)

        first = OptimisationUnderUncertainty(
            scenario_objective,
            scenario_generator,
            config,
            scenario_count=10,
        ).minimise(np.array([0.0, 0.0]))

        second = OptimisationUnderUncertainty(
            scenario_objective,
            scenario_generator,
            config,
            scenario_count=10,
        ).minimise(np.array([0.0, 0.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun

    def test_rejects_negative_risk_weight(self):
        with pytest.raises(ValueError):
            OptimisationUnderUncertainty(
                scenario_objective,
                scenario_generator,
                make_config(),
                risk_weight=-0.1,
            )

    def test_rejects_invalid_scenario_count(self):
        with pytest.raises(ValueError):
            OptimisationUnderUncertainty(
                scenario_objective,
                scenario_generator,
                make_config(),
                scenario_count=0,
            )

class TestVarianceReducedStochasticGradientDescent:
    def test_runs_and_returns_result(self):
        optimiser = VarianceReducedStochasticGradientDescent(
            stochastic_quadratic_objective,
            make_config(max_iterations=20),
            samples_per_epoch=10,
            inner_iterations=5,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0

    def test_moves_towards_minimum(self):
        optimiser = VarianceReducedStochasticGradientDescent(
            stochastic_quadratic_objective,
            make_config(
                learning_rate=0.05,
                max_iterations=30,
                tolerance=1e-5,
            ),
            samples_per_epoch=20,
            inner_iterations=5,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert np.linalg.norm(result.x - 2.0) < np.linalg.norm(
            np.array([0.0, 0.0]) - 2.0
        )

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=10, seed=123)

        first = VarianceReducedStochasticGradientDescent(
            stochastic_quadratic_objective,
            config,
            samples_per_epoch=10,
            inner_iterations=5,
        ).minimise(np.array([0.0, 0.0]))

        second = VarianceReducedStochasticGradientDescent(
            stochastic_quadratic_objective,
            config,
            samples_per_epoch=10,
            inner_iterations=5,
        ).minimise(np.array([0.0, 0.0]))

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun
        assert first.history == second.history

    def test_records_variance_reduction_metadata(self):
        optimiser = VarianceReducedStochasticGradientDescent(
            stochastic_quadratic_objective,
            make_config(max_iterations=5),
            samples_per_epoch=10,
            inner_iterations=3,
        )

        result = optimiser.minimise(np.array([0.0, 0.0]))

        assert result.metadata["variance_reduction"] == "SVRG-style"
        assert result.metadata["samples_per_epoch"] == 10
        assert result.metadata["inner_iterations"] == 3
        assert np.isfinite(result.metadata["gradient_norm"])

    @pytest.mark.parametrize(
        "samples",
        [0, -1, 1.5, True],
    )
    def test_rejects_invalid_samples_per_epoch(self, samples):
        with pytest.raises(ValueError):
            VarianceReducedStochasticGradientDescent(
                stochastic_quadratic_objective,
                make_config(),
                samples_per_epoch=samples,
            )

    @pytest.mark.parametrize(
        "iterations",
        [0, -1, 1.5, True],
    )
    def test_rejects_invalid_inner_iterations(self, iterations):
        with pytest.raises(ValueError):
            VarianceReducedStochasticGradientDescent(
                stochastic_quadratic_objective,
                make_config(),
                inner_iterations=iterations,
            )

    @pytest.mark.parametrize(
        "step",
        [0.0, -1.0, np.nan, np.inf],
    )
    def test_rejects_invalid_gradient_step(self, step):
        with pytest.raises(ValueError):
            VarianceReducedStochasticGradientDescent(
                stochastic_quadratic_objective,
                make_config(),
                gradient_step=step,
            )

    def test_rejects_invalid_initial_point(self):
        optimiser = VarianceReducedStochasticGradientDescent(
            stochastic_quadratic_objective,
            make_config(),
        )

        with pytest.raises(ValueError):
            optimiser.minimise(np.array([np.nan]))

class TestBayesianOptimisationOfSimulation:
    def test_runs_and_returns_result(self):
        optimiser = BayesianOptimisationOfSimulation(
            stochastic_quadratic_objective,
            bounds=[(-1.0, 4.0), (-1.0, 4.0)],
            samples_per_evaluation=10,
            initial_points=5,
            candidate_count=100,
            config=make_config(max_iterations=20),
        )

        result = optimiser.minimise()

        assert result.x.shape == (2,)
        assert np.all(np.isfinite(result.x))
        assert np.isfinite(result.fun)
        assert len(result.history) > 0

    def test_uses_common_random_numbers(self):
        optimiser = BayesianOptimisationOfSimulation(
            stochastic_quadratic_objective,
            bounds=[(-1.0, 4.0)],
            samples_per_evaluation=10,
            config=make_config(),
        )

        assert len(optimiser.scenario_seeds) == 10

    def test_records_simulation_metadata(self):
        optimiser = BayesianOptimisationOfSimulation(
            stochastic_quadratic_objective,
            bounds=[(-1.0, 4.0)],
            samples_per_evaluation=10,
            config=make_config(max_iterations=10),
        )

        result = optimiser.minimise()

        assert result.metadata["samples_per_evaluation"] == 10
        assert result.metadata["common_random_numbers"] is True
        assert len(result.metadata["scenario_seeds"]) == 10

    def test_reproducible_with_same_seed(self):
        config = make_config(max_iterations=10, seed=123)

        first = BayesianOptimisationOfSimulation(
            stochastic_quadratic_objective,
            bounds=[(-1.0, 4.0)],
            samples_per_evaluation=10,
            initial_points=3,
            candidate_count=50,
            config=config,
        ).minimise()

        second = BayesianOptimisationOfSimulation(
            stochastic_quadratic_objective,
            bounds=[(-1.0, 4.0)],
            samples_per_evaluation=10,
            initial_points=3,
            candidate_count=50,
            config=config,
        ).minimise()

        np.testing.assert_array_equal(first.x, second.x)
        assert first.fun == second.fun

    def test_rejects_empty_bounds(self):
        with pytest.raises(ValueError):
            BayesianOptimisationOfSimulation(
                stochastic_quadratic_objective,
                bounds=[],
            )

    def test_rejects_invalid_bounds(self):
        with pytest.raises(ValueError):
            BayesianOptimisationOfSimulation(
                stochastic_quadratic_objective,
                bounds=[(2.0, 1.0)],
            )

    def test_rejects_invalid_sample_count(self):
        with pytest.raises(ValueError):
            BayesianOptimisationOfSimulation(
                stochastic_quadratic_objective,
                bounds=[(-1.0, 1.0)],
                samples_per_evaluation=0,
            )