# Random walks and stochastic processes

This module implements discrete random walks and continuous-time stochastic-process simulation.

The available routines include time-grid construction, Brownian motion, geometric Brownian motion, Euler–Maruyama SDE integration, diffusion-process simulation and one-dimensional particle transport. The Euler–Maruyama interface uses drift and diffusion callbacks of the form `(x, t)`.

::: montecarlo.simulation.random_walks
