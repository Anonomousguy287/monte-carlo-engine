"""Tests for shared Monte Carlo infrastructure."""

import numpy as np
import pytest

from montecarlo.simulation.core import (
    SimulationConfig,
    SimulationContext,
    iter_batches,
)


# SimulationConfig


def test_config_default_values():
    config = SimulationConfig()

    assert config.samples == 100_000
    assert config.seed is None
    assert config.confidence == 0.95
    assert config.batch_size is None


def test_config_accepts_valid_custom_values():
    config = SimulationConfig(
        samples=5_000,
        seed=42,
        confidence=0.99,
        batch_size=250,
    )

    assert config.samples == 5_000
    assert config.seed == 42
    assert config.confidence == 0.99
    assert config.batch_size == 250


@pytest.mark.parametrize("samples", [0, -1, -100])
def test_config_rejects_samples_below_minimum(samples):
    with pytest.raises(ValueError, match="samples must be at least 1"):
        SimulationConfig(samples=samples)


@pytest.mark.parametrize("samples", [1.5, "100", True, False, None])
def test_config_rejects_non_integer_samples(samples):
    with pytest.raises(TypeError, match="samples must be an integer"):
        SimulationConfig(samples=samples)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf"), -float("inf")])
def test_config_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        SimulationConfig(confidence=confidence)


@pytest.mark.parametrize("seed", [-1, -100])
def test_config_rejects_negative_seed(seed):
    with pytest.raises(ValueError, match="seed must be at least 0"):
        SimulationConfig(seed=seed)


@pytest.mark.parametrize("seed", [1.5, "42", True, False])
def test_config_rejects_non_integer_seed(seed):
    with pytest.raises(TypeError, match="seed must be an integer"):
        SimulationConfig(seed=seed)


@pytest.mark.parametrize("batch_size", [0, -1, -50])
def test_config_rejects_batch_size_below_minimum(batch_size):
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        SimulationConfig(batch_size=batch_size)


@pytest.mark.parametrize("batch_size", [1.5, "100", True, False])
def test_config_rejects_non_integer_batch_size(batch_size):
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        SimulationConfig(batch_size=batch_size)


def test_config_is_immutable():
    config = SimulationConfig(samples=100)

    with pytest.raises(AttributeError):
        config.samples = 200


def test_config_accepts_numpy_integer_values():
    config = SimulationConfig(
        samples=np.int64(100),
        seed=np.int64(7),
        batch_size=np.int64(10),
    )

    assert config.samples == 100
    assert config.seed == 7
    assert config.batch_size == 10


# SimulationContext


def test_context_owns_numpy_generator():
    context = SimulationContext(seed=42)

    assert isinstance(context.rng, np.random.Generator)


def test_context_is_reproducible_with_same_seed():
    first = SimulationContext(seed=42)
    second = SimulationContext(seed=42)

    first_values = first.rng.random(20)
    second_values = second.rng.random(20)

    np.testing.assert_array_equal(first_values, second_values)


def test_context_differs_with_different_seeds():
    first = SimulationContext(seed=42)
    second = SimulationContext(seed=43)

    first_values = first.rng.random(20)
    second_values = second.rng.random(20)

    assert not np.array_equal(first_values, second_values)


def test_context_without_seed_can_generate_random_values():
    context = SimulationContext()

    values = context.rng.random(10)

    assert values.shape == (10,)
    assert np.all((values >= 0.0) & (values < 1.0))


def test_spawn_returns_requested_number_of_contexts():
    context = SimulationContext(seed=42)

    children = context.spawn(3)

    assert len(children) == 3
    assert all(isinstance(child, SimulationContext) for child in children)


def test_spawned_contexts_have_independent_random_streams():
    context = SimulationContext(seed=42)
    children = context.spawn(3)

    sequences = [child.rng.random(20) for child in children]

    assert not np.array_equal(sequences[0], sequences[1])
    assert not np.array_equal(sequences[0], sequences[2])
    assert not np.array_equal(sequences[1], sequences[2])


def test_spawn_is_reproducible_from_same_parent_seed():
    first_parent = SimulationContext(seed=123)
    second_parent = SimulationContext(seed=123)

    first_children = first_parent.spawn(3)
    second_children = second_parent.spawn(3)

    for first_child, second_child in zip(first_children, second_children):
        np.testing.assert_array_equal(
            first_child.rng.random(20),
            second_child.rng.random(20),
        )


def test_separate_spawn_calls_produce_new_child_streams():
    context = SimulationContext(seed=42)

    first_child = context.spawn(1)[0]
    second_child = context.spawn(1)[0]

    first_values = first_child.rng.random(20)
    second_values = second_child.rng.random(20)

    assert not np.array_equal(first_values, second_values)


@pytest.mark.parametrize("count", [0, -1, -10])
def test_spawn_rejects_count_below_minimum(count):
    context = SimulationContext(seed=42)

    with pytest.raises(ValueError, match="count must be at least 1"):
        context.spawn(count)


@pytest.mark.parametrize("count", [1.5, "3", True, False, None])
def test_spawn_rejects_non_integer_count(count):
    context = SimulationContext(seed=42)

    with pytest.raises(TypeError, match="count must be an integer"):
        context.spawn(count)


@pytest.mark.parametrize("seed", [-1, -100])
def test_context_rejects_negative_seed(seed):
    with pytest.raises(ValueError, match="seed must be at least 0"):
        SimulationContext(seed=seed)


@pytest.mark.parametrize("seed", [1.5, "42", True, False])
def test_context_rejects_non_integer_seed(seed):
    with pytest.raises(TypeError, match="seed must be an integer"):
        SimulationContext(seed=seed)


# iter_batches


def test_iter_batches_splits_evenly():
    batches = list(iter_batches(total_samples=12, batch_size=4))

    assert batches == [
        slice(0, 4),
        slice(4, 8),
        slice(8, 12),
    ]


def test_iter_batches_handles_final_partial_batch():
    batches = list(iter_batches(total_samples=10, batch_size=4))

    assert batches == [
        slice(0, 4),
        slice(4, 8),
        slice(8, 10),
    ]


def test_iter_batches_handles_total_smaller_than_batch_size():
    batches = list(iter_batches(total_samples=3, batch_size=10))

    assert batches == [slice(0, 3)]


def test_iter_batches_handles_batch_size_equal_to_total():
    batches = list(iter_batches(total_samples=5, batch_size=5))

    assert batches == [slice(0, 5)]


def test_iter_batches_handles_batch_size_of_one():
    batches = list(iter_batches(total_samples=3, batch_size=1))

    assert batches == [
        slice(0, 1),
        slice(1, 2),
        slice(2, 3),
    ]


def test_iter_batches_covers_every_sample_exactly_once():
    total_samples = 23
    batch_size = 6
    batches = list(iter_batches(total_samples, batch_size))

    covered_indices = [
        index
        for batch in batches
        for index in range(batch.start, batch.stop)
    ]

    assert covered_indices == list(range(total_samples))


def test_iter_batches_has_no_gaps_or_overlaps():
    batches = list(iter_batches(total_samples=17, batch_size=5))

    assert batches[0].start == 0
    assert batches[-1].stop == 17

    for previous, current in zip(batches, batches[1:]):
        assert previous.stop == current.start


def test_iter_batches_accepts_zero_total_samples():
    batches = list(iter_batches(total_samples=0, batch_size=5))

    assert batches == []


@pytest.mark.parametrize("total_samples", [-1, -10])
def test_iter_batches_rejects_invalid_total_samples(total_samples):
    with pytest.raises(ValueError, match="total_samples must be at least 0"):
        list(iter_batches(total_samples, batch_size=5))


@pytest.mark.parametrize("batch_size", [0, -1, -10])
def test_iter_batches_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        list(iter_batches(total_samples=10, batch_size=batch_size))


@pytest.mark.parametrize("total_samples", [1.5, "10", True, False])
def test_iter_batches_rejects_non_integer_total_samples(total_samples):
    with pytest.raises(TypeError, match="total_samples must be an integer"):
        list(iter_batches(total_samples, batch_size=5))


@pytest.mark.parametrize("batch_size", [1.5, "5", True, False])
def test_iter_batches_rejects_non_integer_batch_size(batch_size):
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        list(iter_batches(total_samples=10, batch_size=batch_size))


def test_iter_batches_accepts_numpy_integer_values():
    batches = list(
        iter_batches(
            total_samples=np.int64(5),
            batch_size=np.int64(2),
        )
    )

    assert batches == [slice(0, 2), slice(2, 4), slice(4, 5)]
