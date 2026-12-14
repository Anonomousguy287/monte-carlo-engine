"""
Shared helpers for the finance and engineering application scripts.

Everything numerical goes through the native engine (``montecarlo._core``).
The helpers here only smooth over return-type differences (a bare float vs
an object with ``.estimate``), format output, and build reproducible seeds.

ASSUMPTIONS (the only places the scripts guess at behaviour):
  * ``_core.estimate_mean`` etc. return a float or an object exposing
    ``.estimate`` / ``.value``.  ``scalar`` handles both.
  * Batch path simulators return a sequence of path objects (with
    ``.values`` / ``.positions``) or a sequence of plain sequences.
    ``path_values`` handles both.
  * Python callbacks passed to SDE simulators use the argument order set by
    ``CALLBACK_ORDER`` ("tx" -> f(t, x), "x" -> f(x), "xt" -> f(x, t)).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Sequence, Tuple

from montecarlo import _core

Z95 = 1.959963984540054
CALLBACK_ORDER = "tx"

_STD_NORMAL = statistics.NormalDist()


# --------------------------------------------------------------------------
# Type smoothing
# --------------------------------------------------------------------------

def scalar(x: Any) -> float:
    """Coerce a float-or-estimate-object returned by the engine to a float."""
    for name in ("estimate", "value"):
        v = getattr(x, name, None)
        if v is not None and not callable(v):
            return float(v)
    return float(x)


def _attr_sequence(obj: Any, *names: str) -> List[Any]:
    for name in names:
        v = getattr(obj, name, None)
        if v is not None and not callable(v):
            return list(v)
    return list(obj)


def path_values(path: Any) -> List[float]:
    """Values of one simulated path, whatever container the engine returned."""
    return _attr_sequence(path, "values", "positions")


def bounds(interval: Any) -> Tuple[float, float]:
    if hasattr(interval, "lower"):
        return float(interval.lower), float(interval.upper)
    lo, hi = interval
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# Normal helpers
# --------------------------------------------------------------------------

def norm_cdf(x: float) -> float:
    return float(_core.normal_cdf(x, 0.0, 1.0))


def norm_pdf(x: float) -> float:
    return float(_core.normal_pdf(x, 0.0, 1.0))


def norm_ppf(p: float) -> float:
    return _STD_NORMAL.inv_cdf(p)


# --------------------------------------------------------------------------
# Seeds and draws
# --------------------------------------------------------------------------

def stream_seed(master: int, stream: int) -> int:
    """Independent, reproducible seed for stream number ``stream``."""
    return int(_core.derive_seed(master, stream))


def normal_draws(n: int, seed: int, mean: float = 0.0, sd: float = 1.0,
                 parallel: bool = False) -> List[float]:
    if parallel and n >= 50_000:
        options = _core.ParallelOptions()
        options.thread_count = int(_core.default_thread_count())
        return list(_core.parallel_normal_samples(n, mean, sd, seed, options))
    return list(_core.normal_samples(n, mean, sd, seed))


def uniform_draws(n: int, seed: int, lower: float = 0.0,
                  upper: float = 1.0) -> List[float]:
    return list(_core.uniform_samples(n, lower, upper, seed))


# --------------------------------------------------------------------------
# Estimates
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Summary:
    mean: float
    se: float
    lower: float
    upper: float
    n: int

    @property
    def half_width(self) -> float:
        return 0.5 * (self.upper - self.lower)

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def __str__(self) -> str:
        return (f"{self.mean:.6g} (se {self.se:.3g}, "
                f"95% CI [{self.lower:.6g}, {self.upper:.6g}], n={self.n})")


def summarise(values: Sequence[float], z: float = Z95) -> Summary:
    values = list(values)
    mean = scalar(_core.estimate_mean(values))
    se = scalar(_core.estimate_standard_error(values))
    lo, hi = bounds(_core.estimate_confidence_interval(values, z))
    return Summary(mean, se, lo, hi, len(values))


def timed(fn: Callable[..., Any], *args: Any, **kwargs: Any):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


# --------------------------------------------------------------------------
# SDE callback adapter
# --------------------------------------------------------------------------

def sde_callback(fn_tx: Callable[[float, float], float],
                 order: str | None = None) -> Callable[..., float]:
    """Wrap f(t, x) so it matches the argument order the engine expects."""
    order = order or CALLBACK_ORDER
    if order == "tx":
        return fn_tx
    if order == "xt":
        return lambda x, t: fn_tx(t, x)
    if order == "x":
        return lambda x: fn_tx(0.0, x)
    raise ValueError(f"unknown callback order {order!r}")


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def _cell(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    cells = [[_cell(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for row in cells:
        print("  ".join(c.rjust(w) for c, w in zip(row, widths)))


def check(label: str, ok: bool) -> None:
    print(f"  [{'PASS' if ok else 'CHECK'}] {label}")
