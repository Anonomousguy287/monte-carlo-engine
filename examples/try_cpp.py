from montecarlo._cpp import _core

values = _core.uniform_samples(5, seed=123)
print("Random values:", values)

average = _core.estimate_mean(values)
print("Sample mean:", average)

pi_estimate = _core.estimate_pi(1_000_000, seed=123)
print("Estimate of pi:", pi_estimate)
