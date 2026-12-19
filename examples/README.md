# Application Examples

This directory contains practical application examples demonstrating how the Monte Carlo library can be applied to problems in finance, engineering and applied mathematics.

The examples demonstrate the library's capabilities through realistic use cases, combining Monte Carlo simulation techniques with mathematical models to estimate outcomes and analyse simulated results.

**Current scope:** The examples are introductory demonstrations of the library's functionality. They focus on illustrating individual techniques and application areas rather than providing comprehensive, production-level implementations. The collection can be extended in future with more sophisticated models, additional scenarios, deeper analysis and further visualisation.

## Applications

### Finance

- **European Option Pricing** — Demonstrates how Monte Carlo simulation can estimate European call and put option prices, with results compared against the Black–Scholes analytical benchmark.
- **GBM Asset Modelling** — Uses geometric Brownian motion to model asset-price behaviour and examine simulated price paths and their statistical properties.
- **Portfolio Risk Analysis** — Demonstrates how simulated portfolio outcomes can be used to estimate financial risk measures, including Value at Risk (VaR) and Conditional Value at Risk (CVaR).

### Engineering

- **Particle Diffusion** — Uses Monte Carlo simulation to model particle movement and investigate diffusion behaviour.
- **Reliability Analysis** — Demonstrates how simulation can estimate the reliability of systems and components, including comparisons with analytical results where appropriate.

## Running the Examples

Run the examples from the project root directory after installing the Python package. Build the C++ extension if an example requires native functionality.

```bash
python -m examples.applications.finance.european_option_pricing
python -m examples.applications.finance.gbm_asset_modelling
python -m examples.applications.finance.portfolio_risk_analysis

python -m examples.applications.engineering.particle_diffusion
python -m examples.applications.engineering.reliability_analysis

python -m examples.simulation.basic_simulation

python -m examples.optimisation.basic_optimisation
```

The project environment may need to be activated before running the examples.

## Dependencies

The examples use the Monte Carlo library and its associated Python functionality. Examples that use native implementations also require the C++ extension to be built and available.

Any additional dependencies should be documented as they are introduced.

## Future Extensions

The application examples provide a foundation for demonstrating how the Monte Carlo library can be applied to practical problems. They are not intended to be exhaustive implementations of every possible application.

Potential future extensions include:

- **Financial modelling:** Extending option pricing to Asian and American options, exploring alternative stochastic models and introducing more advanced portfolio risk measures.
- **Asset modelling:** Exploring additional stochastic processes, volatility models and more complex market scenarios.
- **Portfolio analysis:** Introducing more sophisticated portfolio optimisation, stress testing and risk decomposition.
- **Particle diffusion:** Extending simulations to higher-dimensional systems, alternative boundary conditions and more complex particle interactions.
- **Reliability engineering:** Exploring more complex component dependencies, repairable systems and additional reliability models.
- **Visualisation and analysis:** Adding plots, comparative analysis and more detailed reporting of simulation results.

These are possible directions for future development rather than requirements for the current project. The existing examples demonstrate the library's current capabilities while leaving room for further development.