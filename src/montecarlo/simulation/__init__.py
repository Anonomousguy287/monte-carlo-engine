"""Simulation module for Monte Carlo estimation and sampling."""

# Import from estimators
from .estimators import (
    Estimate,
    estimate_mean,
    estimate_variance,
    estimate_probability,
    integrate,
)

# Import from sampling
from .sampling import (
    box_muller,
    normal,
    uniform,
    exponential,
    inverse_transform,
)

# Explicitly define the public API of this subpackage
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