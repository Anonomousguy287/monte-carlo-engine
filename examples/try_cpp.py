"""Quick smoke test for the compiled C++ extension."""

import math

from montecarlo._cpp import _core


def main():
    print("Testing compiled C++ backend...\n")

    # 1. Uniform sampling
    values = _core.uniform_samples(5, 0.0, 1.0, seed=123)
    assert len(values) == 5
    assert all(0.0 <= x <= 1.0 for x in values)
    print("PASS: Uniform sampling")

    # 2. Mean estimation
    average = _core.estimate_mean(values)
    expected = sum(values) / len(values)
    assert math.isclose(average, expected)
    print("PASS: Mean estimation")

    # 3. Monte Carlo estimation of pi
    pi_estimate = _core.estimate_pi(1_000_000, seed=123)
    assert math.isfinite(pi_estimate)
    assert abs(pi_estimate - math.pi) < 0.02
    print(f"PASS: Pi estimation ({pi_estimate:.5f})")

    print("\nAll C++ smoke tests passed!")


if __name__ == "__main__":
    main()
