# Gradient-based optimisation

This module implements first- and second-order numerical derivatives and gradient-based optimisation algorithms.

Methods include standard, stochastic and mini-batch gradient descent; momentum and Nesterov acceleration; Adagrad, RMSProp, Adam and AdamW; BFGS and limited-memory BFGS; nonlinear conjugate gradient; Newton's method; and coordinate descent.

Numerical derivatives use finite differences. When an analytical gradient is available, supplying or using it through the relevant interface may avoid the cost and approximation error of finite differences.

::: montecarlo.optimisation.gradient_based
