# Mathematical Theory and Foundations

## Overview

This section documents the mathematical foundations underlying the Monte Carlo simulation and numerical optimisation methods implemented in Monte Carlo Engine.

The objective is to make the mathematical principles behind the library transparent, explain how the algorithms are derived, and connect their theoretical properties to their practical implementations.

Documentation covers the assumptions, mathematical formulations, derivations and limitations of the methods used throughout the library. Where appropriate, worked examples and numerical experiments are provided to demonstrate their behaviour.

## 1. Monte Carlo Methods

Introduces the mathematical foundations of Monte Carlo simulation and stochastic estimation.

Topics include:

- Random variables and probability distributions.
- Expected values, variance and standard deviation.
- Law of Large Numbers.
- Central Limit Theorem.
- Monte Carlo estimation and convergence.
- Numerical integration using random sampling.
- Confidence intervals and estimation error.

## 2. Estimator Derivations

Documents the mathematical formulation and derivation of the estimators implemented in the library.

Topics include:

- Sample mean and sample variance.
- Probability and expected-value estimation.
- Monte Carlo integration, including multidimensional integration.
- Sequential and online estimation.
- Standard error and confidence intervals.
- Covariance, correlation and distribution summaries.
- Estimator bias, consistency and efficiency.

Each estimator should include its mathematical definition, relevant assumptions, derivation and practical interpretation.

## 3. Variance Reduction Techniques

Explains methods used to improve Monte Carlo estimator efficiency by reducing sampling variance.

Topics include:

- Antithetic variates.
- Control variates.
- Importance sampling and importance weighting.
- Common random numbers.
- Importance sampling diagnostics, including effective sample size.
- Variance reduction and efficiency comparisons.

Derivations should explain the underlying mathematical principles, conditions for effectiveness and potential limitations of each technique.

## 4. Probability Distributions and Stochastic Processes

Documents the probability models and stochastic processes used by the simulation module.

Topics include:

- Continuous, discrete and multivariate probability distributions.
- Probability density and mass functions, cumulative distribution functions and distribution moments.
- Inverse transform sampling.
- Rejection, stratified and weighted sampling.
- Markov Chain Monte Carlo, including Metropolis–Hastings and Gibbs sampling.
- Random walks and multidimensional random walks.
- Brownian motion and geometric Brownian motion.
- Stochastic differential equations and numerical discretisation.
- Particle transport and diffusion processes.

## 5. Numerical Optimisation

Documents the mathematical foundations and update equations behind the optimisation algorithms.

Topics include:

- Objective functions and optimisation problems.
- Numerical differentiation and Hessian approximation.
- Gradient descent, stochastic gradient descent and mini-batch methods.
- Momentum and accelerated gradient methods.
- Adagrad, RMSProp, Adam and AdamW.
- Newton's method, BFGS and L-BFGS.
- Conjugate gradient and coordinate descent methods.
- Derivative-free and evolutionary optimisation.
- Constrained optimisation, penalty methods and Lagrangian methods.
- Stochastic approximation and simulation-based optimisation.
- Bayesian optimisation and optimisation under uncertainty.

Where applicable, each algorithm should include its update equations, derivation, convergence considerations and assumptions.

## 6. Numerical Analysis and Convergence

Covers numerical properties relevant to the accuracy, stability and reliability of the implemented methods.

Topics include:

- Numerical error and floating-point precision.
- Convergence rates and stopping criteria.
- Stability and conditioning.
- Finite-difference approximation errors.
- Sampling error and statistical uncertainty.
- MCMC convergence diagnostics, including the Gelman–Rubin diagnostic.
- Numerical limitations of iterative algorithms.

## 7. Worked Examples and Visualisations

Mathematical concepts are supplemented by worked examples and Jupyter notebooks.

These provide numerical experiments, visualisations and comparisons that demonstrate how theoretical methods behave in practice.

The notebooks are intended to complement the mathematical documentation rather than replace formal derivations or API documentation.

## Documentation Approach

Mathematical documentation should aim to provide:

- Clear definitions of mathematical notation.
- Derivations of important estimators and algorithms.
- Explicit assumptions and conditions of applicability.
- Explanation of algorithmic parameters and their effects.
- Discussion of convergence, accuracy and limitations.
- References to relevant mathematical literature where appropriate.

The emphasis is on connecting mathematical theory to the actual implementations within the library. Detailed explanations should reflect the algorithms and methods implemented, distinguishing between theoretical guarantees and practical numerical behaviour.