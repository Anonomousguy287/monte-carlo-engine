
"""Basic Monte Carlo simulation example.

Demonstrates the public simulation API, including random sampling,
statistical estimation, Monte Carlo integration, sequential estimation,
reproducibility and batch processing.

"""

from __future__ import annotations

import numpy as np

from montecarlo.simulation import (
    SimulationConfig,
    SimulationContext,
    SequentialMean,
    estimate_mean,
    estimate_variance,
    estimate_probability,
    integrate,
    integrate_box,
    iter_batches,
    normal,
    uniform,
    exponential,
)


def print_section(title: str) -> None:
    """Print a section heading."""
    print()
    print("=" * 65)
    print(title)
    print("=" * 65)


def print_estimate(name: str, result, analytical_value: float | None = None) -> None:
    """Print an estimate and its uncertainty statistics."""
    lower, upper = result.confidence_interval

    print(f"\n{name}")
    print(f"  Estimate:         {result.value:.6f}")
    print(f"  Standard error:   {result.standard_error:.6f}")
    print(f"  95% confidence:   [{lower:.6f}, {upper:.6f}]")
    print(f"  Samples:          {result.samples:,}")

    if analytical_value is not None:
        error = abs(result.value - analytical_value)
        print(f"  Analytical value: {analytical_value:.6f}")
        print(f"  Absolute error:   {error:.6f}")
        print(
            "  Confidence check: "
            f"{'PASS' if lower <= analytical_value <= upper else 'CHECK'}"
        )


def demonstrate_sampling() -> None:
    """Demonstrate the available random sampling functions."""
    print_section("1. RANDOM SAMPLING")

    rng = np.random.default_rng(12345)

    uniform_samples = uniform(
        low=0.0,
        high=1.0,
        size=100_000,
        rng=rng,
    )

    normal_samples = normal(
        size=100_000,
        rng=np.random.default_rng(12345),
    )

    exponential_samples = exponential(
        scale=2.0,
        size=100_000,
        rng=np.random.default_rng(12345),
    )

    print("Uniform distribution U(0, 1)")
    print(f"  Sample mean:     {np.mean(uniform_samples):.6f}")
    print(f"  Sample variance: {np.var(uniform_samples, ddof=1):.6f}")
    print("  Expected mean:   0.500000")
    print("  Expected var:    0.083333")

    print("\nStandard normal distribution N(0, 1)")
    print(f"  Sample mean:     {np.mean(normal_samples):.6f}")
    print(f"  Sample variance: {np.var(normal_samples, ddof=1):.6f}")
    print("  Expected mean:   0.000000")
    print("  Expected var:    1.000000")

    print("\nExponential distribution (scale = 2)")
    print(f"  Sample mean:     {np.mean(exponential_samples):.6f}")
    print(f"  Sample variance: {np.var(exponential_samples, ddof=1):.6f}")
    print("  Expected mean:   2.000000")
    print("  Expected var:    4.000000")


def demonstrate_estimators() -> None:
    """Demonstrate mean, variance and probability estimation."""
    print_section("2. STATISTICAL ESTIMATION")

    samples = 100_000

    sampler = lambda n, rng: uniform(0.0, 1.0, size=n, rng=rng)

    mean_result = estimate_mean(
        function=lambda x: x,
        sampler=sampler,
        samples=samples,
        seed=12345,
    )

    variance_result = estimate_variance(
        function=lambda x: x,
        sampler=sampler,
        samples=samples,
        seed=12345,
    )

    probability_result = estimate_probability(
        event=lambda x: x < 0.3,
        sampler=sampler,
        samples=samples,
        seed=12345,
    )

    print_estimate("Expected value E[X], X ~ U(0, 1)", mean_result, 0.5)
    print_estimate("Variance Var(X), X ~ U(0, 1)", variance_result, 1.0 / 12.0)
    print_estimate(
        "Probability P(X < 0.3), X ~ U(0, 1)",
        probability_result,
        0.3,
    )


def demonstrate_integration() -> None:
    """Demonstrate one-dimensional and multidimensional integration."""
    print_section("3. MONTE CARLO INTEGRATION")

    # Integral of x^2 from 0 to 1 = 1/3.
    one_dimensional = integrate(
        function=lambda x: x**2,
        lower=0.0,
        upper=1.0,
        samples=200_000,
        seed=12345,
    )

    print_estimate(
        "Integral of x^2 over [0, 1]",
        one_dimensional,
        1.0 / 3.0,
    )

    # Integral of x*y over the unit square = 1/4.
    multidimensional = integrate_box(
        function=lambda x: x[:, 0] * x[:, 1],
        lower=[0.0, 0.0],
        upper=[1.0, 1.0],
        samples=200_000,
        seed=12345,
    )

    print_estimate(
        "Integral of x*y over the unit square",
        multidimensional,
        0.25,
    )


def demonstrate_sequential_estimation() -> None:
    """Demonstrate incremental estimation using batches."""
    print_section("4. SEQUENTIAL ESTIMATION")

    rng = np.random.default_rng(12345)
    observations = rng.normal(loc=5.0, scale=2.0, size=50_000)

    accumulator = SequentialMean(confidence=0.95)

    batch_size = 5_000

    print(f"Processing {len(observations):,} observations")
    print(f"Batch size: {batch_size:,}")

    for batch_number, batch in enumerate(
        iter_batches(len(observations), batch_size),
        start=1,
    ):
        accumulator.update(observations[batch])

        result = accumulator.result()

        print(
            f"  Batch {batch_number:2d}: "
            f"samples={result.samples:6,}, "
            f"mean={result.value:.5f}, "
            f"SE={result.standard_error:.5f}"
        )

    print("\nFinal sequential estimate")
    print(f"  Mean:             {accumulator.mean:.6f}")
    print(f"  Variance:         {accumulator.variance:.6f}")
    print(f"  Standard error:   {accumulator.standard_error:.6f}")
    print(f"  Expected mean:    5.000000")
    print(f"  Expected variance: 4.000000")


def demonstrate_configuration() -> None:
    """Demonstrate simulation configuration and random contexts."""
    print_section("5. SIMULATION CONFIGURATION AND RANDOMNESS")

    config = SimulationConfig(
        samples=20_000,
        seed=12345,
        confidence=0.95,
        batch_size=5_000,
    )

    print("Simulation configuration")
    print(f"  Samples:     {config.samples:,}")
    print(f"  Seed:        {config.seed}")
    print(f"  Confidence:  {config.confidence:.0%}")
    print(f"  Batch size:  {config.batch_size:,}")

    context = SimulationContext(seed=config.seed)

    first_samples = context.rng.random(5)

    print("\nRandom samples from simulation context")
    print(f"  {first_samples}")

    # Child contexts receive independent random streams.
    child_contexts = context.spawn(2)

    first_child = child_contexts[0].rng.random(5)
    second_child = child_contexts[1].rng.random(5)

    print("\nIndependent child random streams")
    print(f"  Child 1: {first_child}")
    print(f"  Child 2: {second_child}")


def demonstrate_reproducibility() -> None:
    """Show that the same seed produces repeatable results."""
    print_section("6. REPRODUCIBILITY")

    first = uniform(
        0.0,
        1.0,
        size=10_000,
        rng=np.random.default_rng(42),
    )

    second = uniform(
        0.0,
        1.0,
        size=10_000,
        rng=np.random.default_rng(42),
    )

    reproducible = np.array_equal(first, second)

    print(f"Same seed produces identical samples: {'PASS' if reproducible else 'FAIL'}")
    print(f"First sample mean:  {np.mean(first):.6f}")
    print(f"Second sample mean: {np.mean(second):.6f}")


def main() -> None:
    """Run all basic simulation demonstrations."""
    print("=" * 65)
    print("MONTE CARLO ENGINE - BASIC SIMULATION EXAMPLE")
    print("=" * 65)

    demonstrate_sampling()
    demonstrate_estimators()
    demonstrate_integration()
    demonstrate_sequential_estimation()
    demonstrate_configuration()
    demonstrate_reproducibility()

    print_section("SIMULATION EXAMPLE COMPLETE")
    print("All demonstrations have finished.")
    print("Results are stochastic; small differences between runs")
    print("are expected when different random seeds are used.")


if __name__ == "__main__":
    main()
