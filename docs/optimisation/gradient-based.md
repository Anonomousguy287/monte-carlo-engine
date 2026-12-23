# Gradient-based optimisation

This module implements numerical differentiation and gradient-based optimisation algorithms. These methods use information about the objective function's gradient, and in some cases its curvature, to guide the search for an optimal solution.

## Numerical derivatives

Numerical derivatives are calculated using finite-difference approximations. These estimate derivatives by evaluating the objective function at nearby points.

When an analytical gradient is available, supplying it through the relevant interface can avoid repeated objective evaluations and reduce the approximation error associated with numerical differentiation.

## Optimisation algorithms

The module includes several families of gradient-based methods:

- **Gradient descent:** standard gradient descent, stochastic gradient descent and mini-batch gradient descent.
- **Momentum methods:** momentum and Nesterov acceleration, which use information from previous updates to influence the search direction.
- **Adaptive learning-rate methods:** Adagrad, RMSProp, Adam and AdamW.
- **Quasi-Newton methods:** BFGS and limited-memory BFGS, which approximate curvature information without explicitly calculating the full Hessian.
- **Conjugate gradient:** nonlinear conjugate gradient methods for constructing successive search directions.
- **Newton's method:** uses second-order derivative information to guide optimisation.
- **Coordinate descent:** updates individual coordinates of the candidate solution rather than all variables simultaneously.

## Choosing a method

The appropriate algorithm depends on the objective function, the dimensionality of the problem and the computational cost of evaluating derivatives.

First-order methods are commonly used when gradient information is available but second-order calculations are too expensive. Adaptive methods adjust their update behaviour during optimisation, while quasi-Newton and Newton methods use curvature information to improve search directions.

Coordinate descent can be useful when updating individual variables is more practical than computing a full gradient.

## API reference

For complete class and method signatures, parameter descriptions, return information, exceptions and usage examples, see the [Gradient-based Optimisation API Reference](../api/python/optimisation-gradient_based.md).