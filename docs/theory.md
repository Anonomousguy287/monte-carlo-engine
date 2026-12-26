# Mathematical Theory and Foundations

## Overview

This section explains the mathematical foundations relevant to the Monte Carlo simulation and numerical optimisation methods implemented in Monte Carlo Engine. Its purpose is to make the principles behind the methods clear and connect mathematical formulations to their practical implementations.

Coverage should follow the current library. A topic may be discussed for mathematical context, but the documentation must distinguish general theory from functionality actually implemented and exposed by the package.

## 1. Monte Carlo Methods

Introduces the foundations of Monte Carlo simulation and stochastic estimation:

- Random variables and probability distributions.
- Expected values, variance and standard deviation.
- Law of Large Numbers and Central Limit Theorem.
- Monte Carlo estimation and convergence.
- Numerical integration using random sampling.
- Confidence intervals and estimation error.

## 2. Estimator Derivations

Documents the mathematical formulation of estimators implemented in the library, where applicable:

- Sample mean and sample variance.
- Probability and expected-value estimation.
- Monte Carlo integration, including multidimensional integration.
- Sequential and online estimation.
- Standard error and confidence intervals.
- Covariance, correlation and distribution summaries.
- Estimator bias, consistency and efficiency.

For each implemented estimator, explain its mathematical definition, assumptions, derivation and practical interpretation.

## 3. Variance Reduction Techniques

Explains variance reduction methods implemented by the library and the conditions under which they can improve estimator efficiency. Relevant topics include antithetic variates, control variates, importance sampling, common random numbers and importance-sampling diagnostics such as effective sample size.

Derivations should explain the underlying principles, conditions for effectiveness and potential limitations. Do not imply that every listed technique is available in the public API unless it is implemented.

## 4. Probability Distributions and Stochastic Processes

Documents probability models and stochastic processes relevant to the simulation module. Depending on implementation coverage, topics may include:

- Continuous, discrete and multivariate probability distributions.
- Probability density and mass functions, cumulative distribution functions and distribution moments.
- Inverse transform, rejection, stratified and weighted sampling.
- Markov Chain Monte Carlo methods, including Metropolis–Hastings and Gibbs sampling.
- Random walks and multidimensional random walks.
- Brownian motion and geometric Brownian motion.
- Stochastic differential equations and numerical discretisation.
- Particle transport and diffusion processes.

The documentation should identify which models and algorithms are directly supported by the library and which are included only as theoretical context.

## 5. Numerical Optimisation

Documents the mathematical foundations and update equations for optimisation algorithms implemented in the optimisation module. Relevant topics may include objective functions, numerical differentiation, gradient-based methods, quasi-Newton methods, derivative-free methods, constrained optimisation and stochastic optimisation.

For each implemented algorithm, include its update equations, assumptions, relevant convergence considerations and limitations. Avoid suggesting that an algorithm is part of the library solely because it appears in a general list of optimisation methods.

## 6. Numerical Analysis and Convergence

Covers numerical properties relevant to the accuracy, stability and reliability of implemented methods:

- Numerical error and floating-point precision.
- Convergence rates and stopping criteria.
- Stability and conditioning.
- Finite-difference approximation errors.
- Sampling error and statistical uncertainty.
- Relevant convergence diagnostics for implemented iterative or sampling algorithms.

## 7. Worked Examples and Visualisations

Worked examples and Jupyter notebooks can supplement the mathematical explanations with numerical experiments, visualisations and comparisons. Notebooks should demonstrate the behaviour of implemented methods and complement, rather than replace, formal derivations and API documentation.

## Documentation Approach

Mathematical documentation should provide:

- Clear definitions of notation.
- Derivations of important estimators and algorithms.
- Explicit assumptions and conditions of applicability.
- Explanations of algorithmic parameters and their effects.
- Discussion of convergence, accuracy and limitations.
- References to relevant mathematical literature where appropriate.

The emphasis is on connecting mathematical theory to the actual implementations. Distinguish theoretical guarantees from practical numerical behaviour, and identify when a result depends on assumptions that may not hold in a particular application.
