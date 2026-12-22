# Constrained optimisation

This module implements methods for objectives subject to equality and/or inequality constraints, as well as linear and quadratic programming interfaces.

The available approaches include quadratic penalties, logarithmic barriers, an interior-point method, augmented Lagrangians, projected gradient descent, an active-set approximation, KKT residual evaluation, simplified sequential quadratic programming, linear programming, quadratic programming and a convex-optimisation interface.

The inequality convention used by the package is `g(x) <= 0`; equality constraints use `h(x) = 0`. Some barrier methods require a strictly feasible initial point, and the simplified educational implementations do not provide general-purpose guarantees for every problem.

::: montecarlo.optimisation.constrained
