from montecarlo import integrate

result = integrate(lambda x: x**2, 0.0, 1.0, samples=500_000, seed=42)
print(f"Estimate: {result.value:.6f}")
print(f"Standard error: {result.standard_error:.6f}")
print(f"95% CI: {result.confidence_interval}")
