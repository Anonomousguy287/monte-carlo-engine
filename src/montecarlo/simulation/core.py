
"""Shared infrastructure for Monte Carlo simulations."""

from collections.abc import Iterator
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np


def _validate_integer(value: int, name: str, minimum: int = 1) -> None:
    """Validate an integer parameter."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration shared by Monte Carlo simulation routines.

    Attributes:
        samples: Total number of samples to generate.
        seed: Optional random seed for reproducibility.
        confidence: Confidence level used for statistical intervals.
        batch_size: Optional number of samples per processing batch.
    """

    samples: int = 100_000
    seed: int | None = None
    confidence: float = 0.95
    batch_size: int | None = None

    def __post_init__(self) -> None:
        _validate_integer(self.samples, "samples")

        if not math.isfinite(self.confidence):
            raise ValueError("confidence must be finite")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1")

        if self.seed is not None:
            _validate_integer(self.seed, "seed", minimum=0)

        if self.batch_size is not None:
            _validate_integer(self.batch_size, "batch_size")


class SimulationContext:
    """Manage random-number generation for a simulation.

    A context owns its own NumPy Generator. Child contexts receive
    independent random streams derived from the parent's SeedSequence.
    """

    def __init__(self, seed: int | None = None) -> None:
        if seed is not None:
            _validate_integer(seed, "seed", minimum=0)

        self._seed_sequence = np.random.SeedSequence(seed)
        self.rng = np.random.default_rng(self._seed_sequence)

    @classmethod
    def _from_seed_sequence(
        cls,
        seed_sequence: np.random.SeedSequence,
    ) -> "SimulationContext":
        """Create a context from an existing SeedSequence."""
        context = cls.__new__(cls)
        context._seed_sequence = seed_sequence
        context.rng = np.random.default_rng(seed_sequence)
        return context

    def spawn(self, count: int) -> list["SimulationContext"]:
        """Create independent child simulation contexts."""
        _validate_integer(count, "count")
        child_sequences = self._seed_sequence.spawn(count)

        return [
            self._from_seed_sequence(sequence)
            for sequence in child_sequences
        ]


def iter_batches(
    total_samples: int,
    batch_size: int,
) -> Iterator[slice]:
    """Generate slices describing consecutive simulation batches.

    The final batch may contain fewer samples than batch_size.
    A total_samples value of zero returns no batches.

    Example:
        total_samples=10, batch_size=4

        slice(0, 4)
        slice(4, 8)
        slice(8, 10)
    """
    _validate_integer(total_samples, "total_samples", minimum=0)
    _validate_integer(batch_size, "batch_size")

    for start in range(0, total_samples, batch_size):
        stop = min(start + batch_size, total_samples)
        yield slice(start, stop)
