"""Benchmark the Python and C++ Monte Carlo backends.

The script measures public API calls, validates each implementation's output,
and writes one CSV containing timings and Python/C++ speedups.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from montecarlo._backend import CPP_AVAILABLE
from montecarlo.simulation import sampling
from montecarlo.simulation.parallel import (
    parallel_mean,
    parallel_normal_samples,
    parallel_pi,
    parallel_uniform_samples,
)


SEED = 42
BACKENDS = ("python", "cpp")


def _build_cases(size: int) -> list[tuple[str, Callable[[str], Callable[[], object]]]]:
    """Return comparable public-API benchmark cases for one workload size."""

    def sampling_uniform(backend: str) -> Callable[[], object]:
        rng = np.random.default_rng(SEED)
        return lambda: sampling.uniform(
            low=0.0, high=1.0, size=size, rng=rng, backend=backend
        )

    def sampling_normal(backend: str) -> Callable[[], object]:
        rng = np.random.default_rng(SEED)
        return lambda: sampling.normal(size=size, rng=rng, backend=backend)

    def sampling_exponential(backend: str) -> Callable[[], object]:
        rng = np.random.default_rng(SEED)
        return lambda: sampling.exponential(
            scale=1.0, size=size, rng=rng, backend=backend
        )

    def parallel_uniform(backend: str) -> Callable[[], object]:
        return lambda: parallel_uniform_samples(
            size, seed=SEED, backend=backend
        )

    def parallel_normal(backend: str) -> Callable[[], object]:
        return lambda: parallel_normal_samples(
            size, seed=SEED, backend=backend
        )

    # Prepare the input outside the timed call: this case measures the
    # public mean API and backend dispatch, not array generation.
    mean_values = np.random.default_rng(SEED).normal(size=size)

    def mean_case(backend: str) -> Callable[[], object]:
        return lambda: parallel_mean(mean_values, backend=backend)

    def pi_case(backend: str) -> Callable[[], object]:
        return lambda: parallel_pi(size, seed=SEED, backend=backend)

    return [
        ("sampling_uniform", sampling_uniform),
        ("sampling_normal", sampling_normal),
        ("sampling_exponential", sampling_exponential),
        ("parallel_uniform_samples", parallel_uniform),
        ("parallel_normal_samples", parallel_normal),
        ("parallel_mean", mean_case),
        ("parallel_pi", pi_case),
    ]


def _validate_result(operation: str, result: object, size: int) -> None:
    """Check that a benchmark result has the expected shape and valid values."""
    if operation in {"parallel_mean", "parallel_pi"}:
        value = float(result)
        if not np.isfinite(value):
            raise ValueError(f"{operation} returned a non-finite result")
        if operation == "parallel_pi" and not 0.0 <= value <= 4.0:
            raise ValueError("parallel_pi returned a value outside [0, 4]")
        return

    values = np.asarray(result, dtype=float)
    if values.shape != (size,):
        raise ValueError(
            f"{operation} returned shape {values.shape}; expected {(size,)}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{operation} returned non-finite samples")


def _measure(
    factory: Callable[[], Callable[[], object]],
    *,
    warmups: int,
    repeats: int,
) -> list[float]:
    """Measure repeated calls, constructing fresh per-call state beforehand."""
    for _ in range(warmups):
        factory()()

    timings: list[float] = []
    for _ in range(repeats):
        call = factory()
        start = time.perf_counter()
        call()
        timings.append(time.perf_counter() - start)

    return timings


def run_benchmarks(
    sizes: list[int],
    warmups: int,
    repeats: int,
    output: Path,
) -> None:
    if not CPP_AVAILABLE:
        raise RuntimeError(
            "The compiled C++ backend is unavailable. Build/install the "
            "extension before running backend benchmarks."
        )

    rows: list[dict[str, object]] = []

    for size in sizes:
        print(f"\nWorkload size: {size:,}")
        cases = _build_cases(size)

        for operation, factory_builder in cases:
            medians: dict[str, float] = {}

            # Validate each backend before collecting timings.
            for backend in BACKENDS:
                validation_call = factory_builder(backend)
                validation_result = validation_call()
                _validate_result(operation, validation_result, size)

                timings = _measure(
                    lambda backend=backend: factory_builder(backend),
                    warmups=warmups,
                    repeats=repeats,
                )
                median = statistics.median(timings)
                medians[backend] = median

                rows.append(
                    {
                        "operation": operation,
                        "backend": backend,
                        "sample_size": size,
                        "median_seconds": median,
                        "min_seconds": min(timings),
                        "max_seconds": max(timings),
                        "repeats": repeats,
                        "speedup_vs_python": "",
                    }
                )

            python_time = medians["python"]
            cpp_time = medians["cpp"]
            speedup = python_time / cpp_time if cpp_time > 0 else float("inf")

            # Store the paired speedup on the C++ row.
            rows[-1]["speedup_vs_python"] = speedup
            print(
                f"  {operation:<28} "
                f"Python {python_time:.6f}s | "
                f"C++ {cpp_time:.6f}s | "
                f"{speedup:.2f}x"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "operation",
        "backend",
        "sample_size",
        "median_seconds",
        "min_seconds",
        "max_seconds",
        "repeats",
        "speedup_vs_python",
    ]

    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nBenchmark results written to: {output}")


def parse_args() -> argparse.Namespace:
    default_output = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "backend_benchmarks.csv"
    )

    parser = argparse.ArgumentParser(
        description="Compare Monte Carlo Python and C++ backends."
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[10_000, 100_000, 1_000_000],
        help="Sample sizes to benchmark (default: 10000 100000 1000000).",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=2,
        help="Warm-up calls per operation and backend (default: 2).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="Timed repetitions per operation and backend (default: 7).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"CSV output path (default: {default_output}).",
    )

    args = parser.parse_args()
    if any(size < 2 for size in args.sizes):
        parser.error("all sample sizes must be at least 2")
    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    try:
        run_benchmarks(
            sizes=args.sizes,
            warmups=args.warmups,
            repeats=args.repeats,
            output=args.output,
        )
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
