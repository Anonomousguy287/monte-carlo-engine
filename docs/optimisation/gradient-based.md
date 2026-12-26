# Gradient-based optimisation

This module implements numerical differentiation and gradient-based optimisation algorithms. These methods use information about the objective function's gradient, and in some cases its curvature, to guide the search for an optimal solution.

Gradient-based methods are particularly useful for continuous optimisation problems where derivative information can be calculated or approximated.

## Numerical derivatives

Numerical derivatives are calculated using finite-difference approximations. These estimate derivatives by evaluating the objective function at nearby points.

When an analytical gradient is available, supplying it through the relevant interface can avoid repeated objective evaluations and reduce the approximation error associated with numerical differentiation.

Numerical differentiation is useful when analytical derivatives are unavailable, but its accuracy depends on the finite-difference step size and the numerical behaviour of the objective function.

## Optimisation algorithms

The module includes several families of gradient-based methods:

- **Gradient descent:** standard gradient descent, stochastic gradient descent and mini-batch gradient descent.
- **Momentum methods:** momentum and Nesterov acceleration, which use information from previous updates to influence the search direction.
- **Adaptive learning-rate methods:** Adagrad, RMSProp, Adam and AdamW, which adapt update sizes using information from previous gradients.
- **Quasi-Newton methods:** BFGS and limited-memory BFGS, which approximate curvature information without explicitly calculating the full Hessian.
- **Conjugate gradient:** nonlinear conjugate gradient methods for constructing successive search directions.
- **Newton's method:** uses second-order derivative information to guide optimisation.
- **Coordinate descent:** updates individual coordinates of the candidate solution rather than all variables simultaneously.

## Choosing a method

The appropriate algorithm depends on the objective function, the dimensionality of the problem and the computational cost of evaluating derivatives.

- **First-order methods** are useful when gradients are available but second-order calculations are too expensive.
- **Momentum methods** use previous updates to influence the search direction and can improve progress in some optimisation problems.
- **Adaptive methods** adjust their update behaviour using information from previous gradients.
- **Quasi-Newton methods** estimate curvature information without requiring the full Hessian matrix.
- **Newton's method** can provide rapid local convergence when its derivative information and numerical requirements are satisfied.
- **Coordinate descent** can be useful when updating individual variables is more practical than computing a full gradient.

The best method depends on the structure of the problem, available derivative information, computational resources and convergence requirements.

## Limitations and practical considerations

Gradient-based algorithms have several limitations that should be considered when selecting and interpreting an optimisation method.

- **Differentiability:** these methods are primarily intended for problems where useful gradient information exists. Non-smooth or discontinuous objectives can make gradient-based optimisation unreliable.
- **Numerical differentiation:** finite-difference approximations can introduce numerical error and may require additional objective evaluations.
- **Initial conditions:** results can depend on the starting point, particularly for non-convex objective functions.
- **Local solutions:** convergence does not guarantee that a global optimum has been found.
- **Learning-rate sensitivity:** first-order and adaptive methods can be sensitive to their learning-rate and other configuration settings.
- **Computational cost:** Newton and quasi-Newton methods may require additional memory or computation to maintain and update curvature information.
- **Convergence interpretation:** satisfying an algorithm's stopping criteria does not independently establish that the returned solution is optimal or suitable for the original problem.

Users should check the returned solution, objective value and convergence information in the context of the original optimisation problem.

## API reference

For complete class and method signatures, parameter descriptions, return information, exceptions and usage examples, see the [Gradient-based Optimisation API Reference](../api/python/optimisation-gradient_based.md).