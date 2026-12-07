"""Monte Carlo simulation and optimisation package."""

# We import from the simulation subpackage (list all functions)
from .simulation import (
    Estimate,
    estimate_mean,
    estimate_variance,
    estimate_probability,
    integrate,
    box_muller,
    normal,
    uniform,
    exponential,
    inverse_transform,
)

# from .optimisation import ...

__version__ = "0.1.0"

# The public API of the entire montecarlo package
__all__ = [
    "Estimate",
    "estimate_mean",
    "estimate_variance",
    "estimate_probability",
    "integrate",
    "box_muller",
    "normal",
    "uniform",
    "exponential",
    "inverse_transform",
]