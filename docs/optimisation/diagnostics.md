# Optimisation diagnostics

This module provides tools for checking derivatives, inspecting constraint violations, comparing convergence histories and iteration counts, counting objective evaluations, and studying initial conditions or hyperparameters.

It also includes numerical-stability inspection and an optional comparison with SciPy. SciPy is imported only when `compare_with_scipy` is called.

Diagnostic results are intended to help analyse an optimisation run; they do not by themselves establish global optimality.

::: montecarlo.optimisation.diagnostics
