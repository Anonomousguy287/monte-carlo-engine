"""Tests for parallel Monte Carlo estimation.

The helper functions are deliberately defined at module level: ProcessPoolExecutor
must be able to pickle them when it starts worker processes.
"""

import math

import numpy as np
import pytest

from montecarlo.simulation.parallel import (
    parallel_estimate_mean,
    batch_simulation,
    spawn_generators,
)


def _normal_sampler(samples, rng):
    """Draw standard-normal samples using the worker's Generator."""
    return rng.normal(size=samples)


def _identity(values):
    return values


def _constant_three(values):
    return np.full_like(values, 3.0, dtype=float)


def _square(values):
    return values**2


def test_parallel_estimate_returns_estimate_with_expected_sample_count():
    result = parallel_estimate_mean(
        function=_identity,
        sampler=_normal_sampler,
        total_samples=1000,
        workers=2,
        seed=123,
    )

    assert result.samples == 1000
    assert isinstance(result.value, float)
    assert isinstance(result.standard_error, float)
    assert len(result.confidence_interval) == 2
    assert result.confidence_interval[0] <= result.value
    assert result.value <= result.confidence_interval[1]


def test_parallel_estimate_is_reproducible_with_same_seed_and_workers():
    kwargs = dict(
        function=_identity,
        sampler=_normal_sampler,
        total_samples=500,
        workers=2,
        seed=456,
    )

    first = parallel_estimate_mean(**kwargs)
    second = parallel_estimate_mean(**kwargs)

    assert first.value == second.value
    assert first.standard_error == second.standard_error
    assert first.confidence_interval == second.confidence_interval
    assert first.samples == second.samples == 500


def test_parallel_estimate_with_one_worker():
    result = parallel_estimate_mean(
        function=_identity,
        sampler=_normal_sampler,
        total_samples=100,
        workers=1,
        seed=7,
    )

    assert result.samples == 100
    assert math.isfinite(result.value)
    assert math.isfinite(result.standard_error)


def test_parallel_estimate_caps_workers_when_there_are_few_samples():
    # Four samples cannot be split among more than two workers because each
    # worker's estimate_mean call needs at least two observations.
    result = parallel_estimate_mean(
        function=_identity,
        sampler=_normal_sampler,
        total_samples=4,
        workers=20,
        seed=8,
    )

    assert result.samples == 4
    assert math.isfinite(result.value)
    assert math.isfinite(result.standard_error)


def _batch_sum(samples, rng):
    return float(np.sum(rng.normal(size=samples)))


def test_spawn_generators_are_reproducible():
    first = spawn_generators(3, seed=123)
    second = spawn_generators(3, seed=123)

    for first_rng, second_rng in zip(first, second):
        np.testing.assert_array_equal(
            first_rng.normal(size=10),
            second_rng.normal(size=10),
        )


def test_spawn_generators_reject_invalid_stream_count():
    with pytest.raises(ValueError, match="streams"):
        spawn_generators(0)


def test_batch_simulation_returns_all_batches():
    results = batch_simulation(
        _batch_sum,
        total_samples=25,
        batch_size=10,
        backend="serial",
        seed=42,
    )

    assert len(results) == 3


def test_batch_simulation_is_reproducible():
    kwargs = dict(
        function=_batch_sum,
        total_samples=100,
        batch_size=20,
        backend="serial",
        seed=42,
    )

    assert batch_simulation(**kwargs) == batch_simulation(**kwargs)


@pytest.mark.parametrize("backend", ["serial", "thread", "process"])
def test_parallel_estimate_supports_execution_backends(backend):
    result = parallel_estimate_mean(
        function=_identity,
        sampler=_normal_sampler,
        total_samples=500,
        workers=2,
        seed=42,
        backend=backend,
    )

    assert result.samples == 500
    assert math.isfinite(result.value)
    assert math.isfinite(result.standard_error)


def test_parallel_estimate_combines_worker_variances():
    from montecarlo.simulation.parallel import _combine_estimates
    from montecarlo.simulation.estimators import Estimate

    results = [
        Estimate(1.0, 1.0, (-1.0, 3.0), 10),
        Estimate(3.0, 1.0, (1.0, 5.0), 10),
    ]

    combined = _combine_estimates(results, 0.95)

    assert combined.samples == 20
    assert combined.value == pytest.approx(2.0)
    assert combined.standard_error > 0.0


def test_batch_simulation_rejects_invalid_backend():
    with pytest.raises(ValueError, match="backend"):
        batch_simulation(
            _batch_sum,
            total_samples=10,
            batch_size=5,
            backend="invalid",
        )
