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
    """Store common settings for a Monte Carlo simulation run.

    The configuration is immutable after construction. Simulation routines
    can use it to obtain a consistent sample count, random seed, confidence
    level and optional batch size.

    Attributes:
        samples: Total number of samples requested. Must be a positive integer.
        seed: Optional non-negative integer seed. ``None`` requests entropy
            from NumPy when a random-number generator is created.
        confidence: Confidence level for statistical intervals, strictly
            between zero and one.
        batch_size: Optional positive number of samples per processing batch.
            ``None`` leaves batching to the calling routine.

    Raises:
        TypeError: If an integer-valued setting is not an integer or is a
            boolean.
        ValueError: If an integer setting is below its minimum, or if
            ``confidence`` is non-finite or outside the open interval (0, 1).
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
    """Own a NumPy random generator and manage related random streams.

    Each context creates a ``numpy.random.Generator`` backed by a
    ``SeedSequence``. Calling :meth:`spawn` derives child seed sequences from
    that sequence, giving each child its own independent random stream.

    Args:
        seed: Optional non-negative integer seed. Supplying the same seed
            reproduces the same initial stream and child-stream sequence.

    Attributes:
        rng: The NumPy ``Generator`` owned by this context. Its state advances
            as random values are drawn.

    Notes:
        Reproducibility depends on using the same seed, the same sequence of
        random operations and compatible NumPy behaviour. Child streams are
        independent streams derived through ``SeedSequence.spawn``; they are
        not copies of the parent's current generator state.

    Raises:
        TypeError: If ``seed`` is not an integer or is a boolean.
        ValueError: If ``seed`` is negative.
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
        """Construct a context using an existing NumPy seed sequence.

        This internal constructor is used by :meth:`spawn` so child contexts
        can use the child ``SeedSequence`` objects produced by NumPy directly.

        Args:
            seed_sequence: Seed sequence that will initialise the new
                context's generator.

        Returns:
            A context owning a generator initialised from ``seed_sequence``.
        """
        context = cls.__new__(cls)
        context._seed_sequence = seed_sequence
        context.rng = np.random.default_rng(seed_sequence)
        return context

    def spawn(self, count: int) -> list["SimulationContext"]:
        """Spawn independent child contexts from this context's seed sequence.

        Args:
            count: Number of child contexts to create. Must be a positive
                integer; booleans are not accepted.

        Returns:
            A list containing ``count`` child contexts, each with its own
            NumPy generator and child seed sequence.

        Raises:
            TypeError: If ``count`` is not an integer or is a boolean.
            ValueError: If ``count`` is less than one.

        Notes:
            Spawning advances the parent ``SeedSequence``'s child-spawning
            state. Repeated calls therefore produce distinct child streams,
            even when the same count is requested.
        """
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
    """Yield slices that partition a workload into consecutive batches.

    The slices are half-open intervals and cover the range from zero up to,
    but not including, ``total_samples``. The final slice may be smaller than
    ``batch_size``. If ``total_samples`` is zero, the iterator yields no
    slices.

    Args:
        total_samples: Total number of items to process. Must be a
            non-negative integer; booleans are not accepted.
        batch_size: Maximum number of items represented by each slice. Must
            be a positive integer; booleans are not accepted.

    Yields:
        Consecutive ``slice`` objects suitable for indexing a sequence or
        array.

    Raises:
        TypeError: If either argument is not an integer or is a boolean.
        ValueError: If ``total_samples`` is negative or ``batch_size`` is
            less than one.

    Example:
        For ``total_samples=10`` and ``batch_size=4``, the yielded slices are
        ``slice(0, 4)``, ``slice(4, 8)`` and ``slice(8, 10)``.
    """
    _validate_integer(total_samples, "total_samples", minimum=0)
    _validate_integer(batch_size, "batch_size")

    for start in range(0, total_samples, batch_size):
        stop = min(start + batch_size, total_samples)
        yield slice(start, stop)
