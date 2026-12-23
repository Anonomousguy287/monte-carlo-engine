# Random walks and stochastic processes

This module implements discrete random walks and continuous-time stochastic-process simulation.

It provides routines for constructing time grids, simulating Brownian motion and geometric Brownian motion, numerically integrating stochastic differential equations, simulating diffusion processes and modelling one-dimensional particle transport.

## Available methods

- **Time grids:** Construct uniformly spaced time points over a specified simulation horizon.
- **Discrete random walks:** Simulate one-dimensional paths with configurable upward and downward increments and an upward-step probability.
- **Brownian motion:** Generate paths with normally distributed independent increments.
- **Geometric Brownian motion:** Simulate positive-valued stochastic processes using a log-Euler discretisation.
- **Euler–Maruyama:** Numerically integrate one-dimensional Itô stochastic differential equations.
- **Diffusion processes:** Provide a convenience interface for Euler–Maruyama diffusion simulation.
- **Particle transport:** Simulate multiple particles subject to constant drift and independent Brownian motion.

## Stochastic differential equations

The Euler–Maruyama implementation approximates processes of the form:

\[
dX_t = a(X_t,t)\,dt + b(X_t,t)\,dW_t
\]

The drift and diffusion callbacks must accept the current state and time as `(x, t)` and return finite real scalar values.

The simulation advances the process over a uniformly spaced time grid using normally distributed Brownian increments.

## Random-number generation and backends

Simulation functions accept an optional NumPy random-number generator. Supplying a generator allows callers to control random-number generation and reproduce runs when the same generator state and sequence of operations are used.

Selected routines support the optional native C++ backend. Backend selection can use automatic dispatch, explicitly request Python execution or require C++ execution. Backend support depends on the particular routine and its parameters.

Python and C++ implementations use different random-number streams, so identical seeds do not guarantee identical paths across backends.

## Practical considerations and limitations

These methods produce discrete approximations of continuous-time stochastic processes. Their accuracy depends on the time-step size and the mathematical properties of the simulated process.

Euler–Maruyama is a numerical approximation rather than an exact SDE solution. Large time steps can introduce significant discretisation error or instability.

Geometric Brownian motion uses a log-Euler discretisation, which preserves positive process values for valid positive initial values.

The particle transport routine uses constant drift and diffusion coefficients. It does not model interactions between particles or spatially varying coefficients.

Random-number reproducibility depends on the generator state and the sequence of random operations. Python and C++ backend results should not be expected to match exactly.

## API reference

::: montecarlo.simulation.random_walks