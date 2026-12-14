"""
Monte Carlo portfolio risk analysis: VaR, CVaR, exposure and diversification.

Sections
  1. Correlated one-period asset returns from the multivariate normal sampler
  2. Portfolio P&L distribution and its summary statistics
  3. VaR and CVaR at several confidence levels vs the parametric normal answer
  4. Sampling error of VaR/CVaR via batch means and independent replications
  5. Risk decomposition: marginal / component CVaR and diversification benefit
  6. Stress scenario: volatilities up, correlations pushed towards one
  7. Horizon scaling: 1-day vs 10-day VaR, square-root-of-time check
  8. Backtest: expected vs observed exceedances (binomial)

Run:  python -m applications.finance.risk_analysis.portfolio_risk_analysis
"""

from __future__ import annotations

import argparse
import math
from typing import List, Sequence

from montecarlo._cpp import _core

from examples.applications.common import (
    banner, check, norm_pdf, norm_ppf, scalar, stream_seed,
    summarise, table,
)

ASSETS = ["Equity US", "Equity EU", "Govt bonds", "Credit", "Commodities"]
WEIGHTS = [0.35, 0.20, 0.25, 0.10, 0.10]
ANNUAL_MU = [0.07, 0.065, 0.025, 0.045, 0.04]
ANNUAL_VOL = [0.18, 0.20, 0.06, 0.09, 0.25]
CORR = [
    [1.00, 0.80, -0.20, 0.45, 0.30],
    [0.80, 1.00, -0.15, 0.45, 0.30],
    [-0.20, -0.15, 1.00, 0.30, -0.05],
    [0.45, 0.45, 0.30, 1.00, 0.15],
    [0.30, 0.30, -0.05, 0.15, 1.00],
]
PORTFOLIO_VALUE = 10_000_000.0
TRADING_DAYS = 252


def covariance(vols: Sequence[float], corr: Sequence[Sequence[float]],
               horizon: float) -> List[List[float]]:
    n = len(vols)
    return [[corr[i][j] * vols[i] * vols[j] * horizon for j in range(n)]
            for i in range(n)]


def simulate_pnl(n: int, seed: int, mu, vols, corr, weights, horizon: float,
                 value: float = PORTFOLIO_VALUE):
    """Return (portfolio P&L list, per-asset P&L matrix as list of rows)."""
    means = [(m - 0.5 * v * v) * horizon for m, v in zip(mu, vols)]
    cov = covariance(vols, corr, horizon)
    log_ret = _core.multivariate_normal_samples(n, means, cov, seed)
    asset_pnl, total = [], []
    for row in log_ret:
        contrib = [value * w * (math.exp(x) - 1.0) for w, x in zip(weights, row)]
        asset_pnl.append(contrib)
        total.append(sum(contrib))
    return total, asset_pnl


def var_cvar(pnl: Sequence[float], level: float):
    """Loss-positive VaR and CVaR from the engine quantile and tail mean."""
    q = scalar(_core.estimate_quantile(pnl, 1.0 - level))
    tail = [x for x in pnl if x <= q]
    cvar = -scalar(_core.estimate_mean(tail))
    return -q, cvar, len(tail)


def parametric(level: float, mean: float, sd: float):
    z = norm_ppf(level)
    var = -(mean - z * sd)
    cvar = -(mean - sd * norm_pdf(z) / (1.0 - level))
    return var, cvar


def portfolio_moments(mu, vols, corr, weights, horizon, value):
    """Delta-normal mean / sd of P&L using the arithmetic-return approximation."""
    cov = covariance(vols, corr, horizon)
    mean = value * sum(w * m for w, m in zip(weights, mu)) * horizon
    var = sum(weights[i] * weights[j] * cov[i][j]
              for i in range(len(weights)) for j in range(len(weights)))
    return mean, value * math.sqrt(var)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--scenarios", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()
    n, seed = args.scenarios, args.seed
    h1 = 1.0 / TRADING_DAYS

    banner(f"Portfolio risk  value={PORTFOLIO_VALUE:,.0f}  "
           f"{len(ASSETS)} assets  {n:,} scenarios")

    # 1 ------------------------------------------------------------------
    banner("1. Simulated asset returns")
    cov1 = covariance(ANNUAL_VOL, CORR, h1)
    means1 = [(m - 0.5 * v * v) * h1 for m, v in zip(ANNUAL_MU, ANNUAL_VOL)]
    draws = _core.multivariate_normal_samples(n, means1, cov1, seed)
    cols = [[row[i] for row in draws] for i in range(len(ASSETS))]
    rows = []
    for i, name in enumerate(ASSETS):
        sd = scalar(_core.estimate_standard_deviation(cols[i]))
        rows.append([name, scalar(_core.estimate_mean(cols[i])) * TRADING_DAYS,
                     ANNUAL_MU[i] - 0.5 * ANNUAL_VOL[i] ** 2,
                     sd * math.sqrt(TRADING_DAYS), ANNUAL_VOL[i]])
    table(["asset", "ann_mean_sim", "ann_mean_theory", "ann_vol_sim",
           "ann_vol_theory"], rows)
    worst = 0.0
    for i in range(len(ASSETS)):
        for j in range(i + 1, len(ASSETS)):
            worst = max(worst, abs(
                scalar(_core.estimate_correlation(cols[i], cols[j])) - CORR[i][j]))
    print(f"  largest |sample corr - target corr| = {worst:.4f}")
    check("sample correlations within 0.01 of target", worst < 0.01)

    # 2 ------------------------------------------------------------------
    banner("2. One-day portfolio P&L")
    pnl, asset_pnl = simulate_pnl(n, seed, ANNUAL_MU, ANNUAL_VOL, CORR,
                                  WEIGHTS, h1)
    s = summarise(pnl)
    table(["statistic", "value"], [
        ["mean P&L", s.mean], ["standard error", s.se],
        ["std deviation", scalar(_core.estimate_standard_deviation(pnl))],
        ["median", scalar(_core.estimate_median(pnl))],
        ["skewness", scalar(_core.statistics_skewness(pnl))],
        ["excess kurtosis", scalar(_core.statistics_excess_kurtosis(pnl))],
        ["worst scenario", min(pnl)], ["best scenario", max(pnl)],
    ])
    print("  Skew/kurtosis are small but non-zero because exp() of normal "
          "returns is slightly lognormal.")

    # 3 ------------------------------------------------------------------
    banner("3. VaR and CVaR: Monte Carlo vs delta-normal")
    p_mean, p_sd = portfolio_moments(ANNUAL_MU, ANNUAL_VOL, CORR, WEIGHTS, h1,
                                     PORTFOLIO_VALUE)
    rows = []
    for level in (0.90, 0.95, 0.99, 0.999):
        v, c, k = var_cvar(pnl, level)
        pv, pc = parametric(level, p_mean, p_sd)
        rows.append([f"{level:.1%}", v, pv, v / pv - 1.0, c, pc, k])
    table(["level", "MC VaR", "normal VaR", "VaR diff", "MC CVaR",
           "normal CVaR", "tail_n"], rows)
    check("CVaR >= VaR at every level",
          all(r[4] >= r[1] for r in rows))

    # 4 ------------------------------------------------------------------
    banner("4. Sampling error of the risk estimates")
    level = 0.99
    batch_size = n // 20
    batch_means = list(_core.estimate_batch_means(pnl, batch_size))
    print(f"  {len(batch_means)} batches of {batch_size:,}: mean P&L per batch "
          f"sd = {scalar(_core.estimate_standard_deviation(batch_means)):,.1f}")
    vars_, cvars = [], []
    reps, m = 40, 25_000
    for i in range(reps):
        p, _ = simulate_pnl(m, stream_seed(seed, 100 + i), ANNUAL_MU,
                            ANNUAL_VOL, CORR, WEIGHTS, h1)
        v, c, _ = var_cvar(p, level)
        vars_.append(v)
        cvars.append(c)
    sv, sc = summarise(vars_), summarise(cvars)
    table(["measure", "mean of reps", "sd across reps", "rel. sd"], [
        [f"VaR {level:.0%}", sv.mean,
         scalar(_core.estimate_standard_deviation(vars_)),
         scalar(_core.estimate_standard_deviation(vars_)) / sv.mean],
        [f"CVaR {level:.0%}", sc.mean,
         scalar(_core.estimate_standard_deviation(cvars)),
         scalar(_core.estimate_standard_deviation(cvars)) / sc.mean],
    ])
    print(f"  ({reps} independent runs of {m:,} scenarios each; the sd across "
          "runs is the Monte Carlo error you would see at this sample size)")

    # 5 ------------------------------------------------------------------
    banner("5. Risk decomposition (99% CVaR)")
    v99, c99, _ = var_cvar(pnl, 0.99)
    q99 = -v99
    idx = [i for i, x in enumerate(pnl) if x <= q99]
    comp = []
    for a, name in enumerate(ASSETS):
        comp.append(-scalar(_core.estimate_mean([asset_pnl[i][a] for i in idx])))
    stand_alone = []
    for a in range(len(ASSETS)):
        alone = [row[a] for row in asset_pnl]
        stand_alone.append(var_cvar(alone, 0.99)[1])
    table(["asset", "weight", "component CVaR", "% of total",
           "stand-alone CVaR"],
          [[ASSETS[a], WEIGHTS[a], comp[a], comp[a] / c99, stand_alone[a]]
           for a in range(len(ASSETS))])
    benefit = sum(stand_alone) - c99
    print(f"  portfolio CVaR {c99:,.0f}; sum of stand-alone CVaRs "
          f"{sum(stand_alone):,.0f}")
    print(f"  diversification benefit {benefit:,.0f} "
          f"({benefit / sum(stand_alone):.1%} of undiversified risk)")
    check("component CVaRs sum to total CVaR",
          abs(sum(comp) - c99) < 1e-6 * c99)

    # 6 ------------------------------------------------------------------
    banner("6. Stress scenario")
    stress_vol = [1.5 * v for v in ANNUAL_VOL]
    stress_corr = [[1.0 if i == j else 0.5 * CORR[i][j] + 0.5
                    for j in range(5)] for i in range(5)]
    stress_pnl, _ = simulate_pnl(n, stream_seed(seed, 6), ANNUAL_MU,
                                 stress_vol, stress_corr, WEIGHTS, h1)
    rows = []
    for level in (0.95, 0.99):
        bv, bc, _ = var_cvar(pnl, level)
        sv_, sc_, _ = var_cvar(stress_pnl, level)
        rows.append([f"{level:.0%}", bv, sv_, sv_ / bv, bc, sc_, sc_ / bc])
    table(["level", "base VaR", "stress VaR", "x", "base CVaR", "stress CVaR",
           "x"], rows)
    print("  Stress: volatilities x1.5 and every correlation moved halfway "
          "to +1.")

    # 7 ------------------------------------------------------------------
    banner("7. Horizon scaling")
    rows = []
    v1 = var_cvar(pnl, 0.99)[0]
    for days in (1, 5, 10, 21):
        p, _ = simulate_pnl(n // 2, stream_seed(seed, 70 + days), ANNUAL_MU,
                            ANNUAL_VOL, CORR, WEIGHTS, days * h1)
        v, c, _ = var_cvar(p, 0.99)
        rows.append([days, v, v1 * math.sqrt(days), v / (v1 * math.sqrt(days)), c])
    table(["horizon_days", "MC VaR99", "1d VaR x sqrt(days)", "ratio",
           "MC CVaR99"], rows)
    print("  Ratios fall below 1 as the horizon grows: the positive expected "
          "return accumulates like t while the volatility term grows like "
          "sqrt(t), so it offsets a larger share of the loss quantile.")

    # 8 ------------------------------------------------------------------
    banner("8. Backtest of the 99% VaR over 250 trading days")
    var99 = var_cvar(pnl, 0.99)[0]
    days = 250
    p = 0.01
    hist, _ = simulate_pnl(days * 200, stream_seed(seed, 8), ANNUAL_MU,
                           ANNUAL_VOL, CORR, WEIGHTS, h1)
    counts = []
    for y in range(200):
        window = hist[y * days:(y + 1) * days]
        counts.append(sum(1 for x in window if x < -var99))
    mean_exc = scalar(_core.estimate_mean([float(c) for c in counts]))
    print(f"  expected exceedances per year = {days * p:.2f}, "
          f"observed average over 200 simulated years = {mean_exc:.2f}")
    rows = []
    for k in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        pmf = float(_core.binomial_pmf(k, days, p))
        emp = sum(1 for c in counts if c == k) / len(counts)
        rows.append([k, pmf, emp, 1.0 - float(_core.binomial_cdf(k - 1, days, p))
                     if k > 0 else 1.0])
    table(["exceedances", "binomial pmf", "empirical freq", "P(X >= k)"], rows)
    reject = 1.0 - float(_core.binomial_cdf(4, days, p))
    red = 1.0 - float(_core.binomial_cdf(9, days, p))
    print(f"  Under a correct model P(5+ exceedances) = {reject:.3f} and "
          f"P(10+) = {red:.5f}. The Basel traffic-light scheme treats 5-9 "
          "exceedances as the yellow zone and 10+ as red.")
    mom = _core.binomial_moments(days, p)
    print(f"  binomial mean {mom.mean:.2f}, variance {mom.variance:.2f}\n")


if __name__ == "__main__":
    main()
