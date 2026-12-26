
# Examples

This directory contains practical examples demonstrating how Monte Carlo Engine can be applied to simulation, numerical optimisation and problems in finance and engineering.

The examples combine Monte Carlo techniques with mathematical models to estimate outcomes and analyse simulated results.

**Current scope:** These examples are introductory demonstrations of the library's functionality. They illustrate individual techniques and application areas rather than providing comprehensive, production-level implementations.

## Applications

### Finance

- **European Option Pricing** — Estimates European call and put option prices using Monte Carlo simulation, with results compared against the Black–Scholes analytical benchmark.
- **GBM Asset Modelling** — Uses geometric Brownian motion to simulate asset-price behaviour and examine simulated price paths.
- **Portfolio Risk Analysis** — Uses simulated portfolio outcomes to estimate Value at Risk (VaR) and Conditional Value at Risk (CVaR).

### Engineering

- **Particle Diffusion** — Simulates particle movement to investigate diffusion behaviour.
- **Reliability Analysis** — Estimates system and component reliability using Monte Carlo simulation, including analytical comparisons where appropriate.

## Running the Examples

Run examples from the project root after installing the Python package:

```bash
python -m examples.applications.finance.european_option_pricing
python -m examples.applications.finance.gbm_asset_modelling
python -m examples.applications.finance.portfolio_risk_analysis

python -m examples.applications.engineering.particle_diffusion
python -m examples.applications.engineering.reliability_analysis

python -m examples.simulation.basic_simulation
python -m examples.optimisation.basic_optimisation
```

Activate the project virtual environment before running the commands.

Examples requiring native functionality also need the C++ extension to be built and available.

## Dependencies

The examples use the Monte Carlo Engine package and its associated Python dependencies. Any additional dependencies required by individual examples should be documented alongside them.
