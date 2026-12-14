"""
Geometric Brownian motion asset modelling.

Sections
  1. Exact-solution paths from the native GBM simulator
  2. Terminal distribution vs the analytical lognormal (moments, CDF, quantiles)
  3. Log-return diagnostics: mean, volatility, skewness, kurtosis, normality
  4. Martingale check: E[e^{-mu t} S_t] = S0 at every time step
  5. SDE route: Euler-Maruyama and Milstein with user-supplied callbacks
  6. Weak-convergence study of the Euler scheme (error vs steps)
  7. Path-dependent statistics: running max/min, drawdown, hitting probability
  8. Related processes: Brownian motion and parameter sensitivity

Run:  python -m applications.finance.asset_models.gbm_asset_modelling
"""

from __future__ import annotations

import argparse
import math
from typing import List, Sequence

from montecarlo import _core

from montecarlo.applications.common import (
    banner, check, norm_cdf, norm_ppf, path_values, scalar, sde_callback,
    stream_seed, summarise, table, timed,
)


def gbm_options(s0, mu, sigma, t):
    o = _core.GeometricBrownianOptions()
    o.initial_value, o.drift, o.volatility, o.duration = s0, mu, sigma, t
    return o


def simulate_gbm(path_count, steps, seed, s0, mu, sigma, t) -> List[List[float]]:
    paths = _core.simulate_geometric_brownian_motion_batch(
        path_count, steps, seed, gbm_options(s0, mu, sigma, t))
    return [path_values(p) for p in paths]


def column(paths: Sequence[Sequence[float]], j: int) -> List[float]:
    return [p[j] for p in paths]


def log_returns(path: Sequence[float]) -> List[float]:
    return [math.log(b / a) for a, b in zip(path[:-1], path[1:])]


# --------------------------------------------------------------------------
# Hitting probability for GBM (reflection principle), used as a reference.
# P(max_{u<=T} S_u >= B) for B > S0.
# --------------------------------------------------------------------------

def gbm_hit_probability(s0, b, mu, sigma, t) -> float:
    nu = mu - 0.5 * sigma ** 2
    a = math.log(b / s0)
    st = sigma * math.sqrt(t)
    return (1.0 - norm_cdf((a - nu * t) / st)
            + math.exp(2.0 * nu * a / sigma ** 2) * norm_cdf((-a - nu * t) / st))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--paths", type=int, default=20_000)
    ap.add_argument("--steps", type=int, default=252)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    s0, mu, sigma, t = 100.0, 0.08, 0.30, 1.0
    n, steps, seed = args.paths, args.steps, args.seed
    dt = t / steps
    banner(f"GBM  S0={s0} mu={mu} sigma={sigma} T={t}  paths={n} steps={steps}")

    # 1 ------------------------------------------------------------------
    banner("1. Native GBM simulation")
    paths, secs = timed(simulate_gbm, n, steps, seed, s0, mu, sigma, t)
    print(f"  {n} paths x {len(paths[0]) - 1} steps in {secs:.3f}s")
    one = _core.simulate_geometric_brownian_motion(steps, seed, gbm_options(
        s0, mu, sigma, t))
    print(f"  single path: first={path_values(one)[0]:.3f} "
          f"last={path_values(one)[-1]:.3f}, "
          f"time grid {one.times[0]:.3f}..{one.times[-1]:.3f}")
    check("all paths start at S0", all(abs(p[0] - s0) < 1e-9 for p in paths))
    check("all prices strictly positive",
          all(v > 0 for p in paths[:2000] for v in p))

    # 2 ------------------------------------------------------------------
    banner("2. Terminal distribution vs lognormal")
    st = column(paths, -1)
    log_mean = math.log(s0) + (mu - 0.5 * sigma ** 2) * t
    log_sd = sigma * math.sqrt(t)
    mom = _core.lognormal_moments(log_mean, log_sd)
    mean_s = summarise(st)
    table(["statistic", "analytical", "simulated"], [
        ["mean", mom.mean, mean_s.mean],
        ["variance", mom.variance, scalar(_core.estimate_sample_variance(st))],
        ["skewness", mom.skewness, scalar(_core.statistics_skewness(st))],
        ["excess kurtosis", mom.excess_kurtosis,
         scalar(_core.statistics_excess_kurtosis(st))],
        ["median", math.exp(log_mean), scalar(_core.estimate_median(st))],
    ])
    check("analytical mean inside the 95% CI of the simulated mean",
          mean_s.contains(mom.mean))

    qrows = []
    for prob in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
        sim_q = scalar(_core.estimate_quantile(st, prob))
        qrows.append([prob, math.exp(log_mean + log_sd * norm_ppf(prob)), sim_q])
    table(["probability", "lognormal_quantile", "simulated_quantile"], qrows)

    rows = []
    for level in (80.0, 100.0, 120.0, 150.0):
        analytic = 1.0 - float(_core.lognormal_cdf(level, log_mean, log_sd))
        hits = [v > level for v in st]
        emp = scalar(_core.estimate_probability_of_event(hits))
        se = math.sqrt(max(emp * (1 - emp), 1e-12) / n)
        rows.append([f"P(S_T > {level:g})", analytic, emp, se,
                     abs(emp - analytic) < 3 * se])
    table(["event", "analytical", "simulated", "binomial_se", "within_3se"], rows)

    # 3 ------------------------------------------------------------------
    banner("3. Log-return diagnostics (pooled over paths)")
    pooled: List[float] = []
    for p in paths[:2000]:
        pooled.extend(log_returns(p))
    exp_mean, exp_sd = (mu - 0.5 * sigma ** 2) * dt, sigma * math.sqrt(dt)
    table(["statistic", "theory", "simulated"], [
        ["mean per step", exp_mean, scalar(_core.estimate_mean(pooled))],
        ["sd per step", exp_sd, scalar(_core.estimate_standard_deviation(pooled))],
        ["annualised vol", sigma,
         scalar(_core.estimate_standard_deviation(pooled)) / math.sqrt(dt)],
        ["skewness", 0.0, scalar(_core.statistics_skewness(pooled))],
        ["excess kurtosis", 0.0, scalar(_core.statistics_excess_kurtosis(pooled))],
    ])
    # Independence of successive returns: lag-1 correlation should be ~0.
    lag_a = [r for p in paths[:2000] for r in log_returns(p)[:-1]]
    lag_b = [r for p in paths[:2000] for r in log_returns(p)[1:]]
    rho = scalar(_core.estimate_correlation(lag_a, lag_b))
    print(f"  lag-1 autocorrelation of log-returns = {rho:+.4f}")
    check("|lag-1 autocorrelation| < 0.01", abs(rho) < 0.01)

    # Online statistics over a single long path.
    acc = _core.OnlineStatistics()
    for r in log_returns(paths[0]):
        acc.add(r)
    print(f"  OnlineStatistics on path 0: n={acc.count()} "
          f"mean={acc.mean():.5f} sd={acc.sample_standard_deviation():.5f} "
          f"skew={acc.skewness():.3f} ex.kurt={acc.excess_kurtosis():.3f}")

    # 4 ------------------------------------------------------------------
    banner("4. Martingale check: discounted-by-drift mean equals S0")
    rows = []
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        j = int(round(frac * steps))
        tj = j * dt
        scaled = [v * math.exp(-mu * tj) for v in column(paths, j)]
        s = summarise(scaled)
        rows.append([f"t={tj:.3f}", s.mean, s.se, s.contains(s0)])
    table(["time", "E[e^{-mu t} S_t]", "se", "covers_S0"], rows)

    # 5 ------------------------------------------------------------------
    banner("5. SDE route: Euler-Maruyama and Milstein with callbacks")
    drift = sde_callback(lambda tt, x: mu * x)
    diff = sde_callback(lambda tt, x: sigma * x)
    diff_prime = sde_callback(lambda tt, x: sigma)
    m = min(n, 4000)
    em_paths = _core.simulate_sde_euler_maruyama_batch(
        m, steps, stream_seed(seed, 1), s0, t, drift, diff)
    em_final = [path_values(p)[-1] for p in em_paths]
    mil_final = [path_values(_core.simulate_sde_milstein(
        steps, stream_seed(seed, 100 + i), s0, t, drift, diff, diff_prime))[-1]
        for i in range(min(m, 1500))]
    exact_mean = s0 * math.exp(mu * t)
    table(["scheme", "mean S_T", "se", "exact E[S_T]", "covers"],
          [[name, s.mean, s.se, exact_mean, s.contains(exact_mean)]
           for name, s in (("Euler-Maruyama", summarise(em_final)),
                           ("Milstein", summarise(mil_final)),
                           ("exact GBM", summarise(st)))])
    em_var = scalar(_core.estimate_sample_variance(em_final))
    print(f"  Euler var(S_T) = {em_var:.1f}, exact = {mom.variance:.1f}")

    # 6 ------------------------------------------------------------------
    banner("6. Euler-Maruyama discretisation bias in E[S_T]")
    # For GBM the Euler mean is known exactly: E[S_T] = S0 (1 + mu dt)^N, so
    # the bias is deterministic and can be compared with the simulation.
    reps = 6_000
    rows = []
    for ns in (2, 4, 8, 16, 64):
        ps = _core.simulate_sde_euler_maruyama_batch(
            reps, ns, stream_seed(seed, 7000 + ns), s0, t, drift, diff)
        sm = summarise([path_values(p)[-1] for p in ps])
        euler_mean = s0 * (1.0 + mu * t / ns) ** ns
        rows.append([ns, exact_mean, euler_mean, euler_mean - exact_mean,
                     sm.mean, sm.se])
    table(["steps", "exact E[S_T]", "Euler E[S_T] (theory)", "bias (theory)",
           "simulated mean", "se"], rows)
    print("  The bias shrinks like 1/steps (weak order 1) but is far below "
          "the Monte Carlo standard error once steps >= 8,")
    print("  so the simulated column cannot resolve it; only the theory "
          "column shows the trend.")

    # 7 ------------------------------------------------------------------
    banner("7. Path-dependent statistics")
    run_max = [max(p) for p in paths]
    run_min = [min(p) for p in paths]
    drawdowns = []
    for p in paths:
        peak, worst = p[0], 0.0
        for v in p:
            peak = max(peak, v)
            worst = max(worst, (peak - v) / peak)
        drawdowns.append(worst)
    barrier = 140.0
    hit_sim = scalar(_core.estimate_probability_of_event(
        [mx >= barrier for mx in run_max]))
    hit_exact = gbm_hit_probability(s0, barrier, mu, sigma, t)
    table(["statistic", "mean", "se", "median", "95th pct"], [
        [name, s.mean, s.se, scalar(_core.estimate_median(v)),
         scalar(_core.estimate_quantile(v, 0.95))]
        for name, v in (("running max", run_max), ("running min", run_min),
                        ("max drawdown", drawdowns))
        for s in (summarise(v),)
    ])
    print(f"  P(max >= {barrier:g}): simulated {hit_sim:.4f} vs "
          f"continuous-time {hit_exact:.4f}")
    print("  (discrete monitoring misses crossings between steps, so the "
          "simulated value sits slightly below the continuous one)")
    check("simulated hit probability <= continuous + 3 se",
          hit_sim <= hit_exact + 3 * math.sqrt(hit_exact * (1 - hit_exact) / n))

    # 8 ------------------------------------------------------------------
    banner("8. Brownian motion and parameter sensitivity")
    bo = _core.BrownianOptions()
    bo.initial_value, bo.duration, bo.volatility = 0.0, t, 1.0
    bm = _core.simulate_brownian_motion_batch(5000, steps, seed, bo)
    bm_final = [path_values(p)[-1] for p in bm]
    print(f"  Brownian W_T: mean {scalar(_core.estimate_mean(bm_final)):+.4f} "
          f"(0), var {scalar(_core.estimate_sample_variance(bm_final)):.4f} "
          f"({t:g})")

    rows = []
    for sg in (0.1, 0.2, 0.3, 0.4, 0.6):
        f = column(simulate_gbm(4000, 12, stream_seed(seed, int(sg * 100)),
                                s0, mu, sg, t), -1)
        sm = math.exp(math.log(s0) + (mu - 0.5 * sg * sg) * t)
        rows.append([sg, scalar(_core.estimate_mean(f)),
                     scalar(_core.estimate_median(f)), sm,
                     scalar(_core.estimate_quantile(f, 0.05))])
    table(["sigma", "mean", "median", "theory_median", "5% quantile"], rows)
    print("  Mean is invariant to sigma (drift mu), the median falls as "
          "sigma grows: the volatility drag -sigma^2/2.\n")


if __name__ == "__main__":
    main()
