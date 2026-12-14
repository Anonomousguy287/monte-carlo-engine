"""
European option pricing with the Monte Carlo engine.

Sections
  1. Black-Scholes closed form (the reference every estimator is judged by)
  2. Plain Monte Carlo price with confidence interval, calls and puts
  3. Put-call parity check on simulated prices
  4. Variance reduction: antithetic, control variate, stratified
  5. Importance sampling for a deep out-of-the-money call, with diagnostics
  6. Greeks (delta, vega) using common random numbers
  7. Convergence study: error vs sample size and the empirical rate
  8. Precision-targeted sample size and repeatability

Run:  python -m applications.finance.option_pricing.european_option_pricing
"""

from __future__ import annotations

import argparse
import math
from typing import List

from montecarlo._cpp import _core

from examples.applications.common import (
    Z95, banner, check, norm_cdf, norm_pdf, norm_ppf, normal_draws,
    scalar, stream_seed, summarise, table, timed,
)


# 1. Closed form

def black_scholes(s0: float, k: float, r: float, q: float, sigma: float,
                  t: float, call: bool = True) -> float:
    sd = sigma * math.sqrt(t)
    d1 = (math.log(s0 / k) + (r - q + 0.5 * sigma ** 2) * t) / sd
    d2 = d1 - sd
    df, dq = math.exp(-r * t), math.exp(-q * t)
    if call:
        return s0 * dq * norm_cdf(d1) - k * df * norm_cdf(d2)
    return k * df * norm_cdf(-d2) - s0 * dq * norm_cdf(-d1)


def bs_delta(s0, k, r, q, sigma, t, call=True) -> float:
    d1 = (math.log(s0 / k) + (r - q + 0.5 * sigma ** 2) * t) / (sigma * math.sqrt(t))
    dq = math.exp(-q * t)
    return dq * norm_cdf(d1) if call else dq * (norm_cdf(d1) - 1.0)


def bs_vega(s0, k, r, q, sigma, t) -> float:
    d1 = (math.log(s0 / k) + (r - q + 0.5 * sigma ** 2) * t) / (sigma * math.sqrt(t))
    return s0 * math.exp(-q * t) * norm_pdf(d1) * math.sqrt(t)


# Payoffs on simulated terminal prices

def terminal_prices(z: List[float], s0, r, q, sigma, t) -> List[float]:
    drift = (r - q - 0.5 * sigma ** 2) * t
    vol = sigma * math.sqrt(t)
    return [s0 * math.exp(drift + vol * zi) for zi in z]


def discounted_payoffs(prices: List[float], k: float, r: float, t: float,
                       call: bool = True) -> List[float]:
    df = math.exp(-r * t)
    if call:
        return [df * max(p - k, 0.0) for p in prices]
    return [df * max(k - p, 0.0) for p in prices]


def mc_price(n, seed, s0, k, r, q, sigma, t, call=True, parallel=True):
    z = normal_draws(n, seed, parallel=parallel)
    prices = terminal_prices(z, s0, r, q, sigma, t)
    return summarise(discounted_payoffs(prices, k, r, t, call)), prices


# 4. Variance reduction

def price_antithetic(n, seed, s0, k, r, q, sigma, t, call=True):
    """n/2 normal draws z, each paired with -z; the pair average is one sample."""
    half = n // 2
    z = normal_draws(half, seed)
    up = discounted_payoffs(terminal_prices(z, s0, r, q, sigma, t), k, r, t, call)
    dn = discounted_payoffs(terminal_prices([-v for v in z], s0, r, q, sigma, t),
                            k, r, t, call)
    pair_means = [0.5 * (a + b) for a, b in zip(up, dn)]
    return summarise(pair_means), up, dn


def price_control_variate(n, seed, s0, k, r, q, sigma, t, call=True):
    """Control: discounted terminal price, whose mean is known exactly."""
    z = normal_draws(n, seed)
    prices = terminal_prices(z, s0, r, q, sigma, t)
    payoffs = discounted_payoffs(prices, k, r, t, call)
    df = math.exp(-r * t)
    control = [df * p for p in prices]
    control_mean = s0 * math.exp(-q * t)          # E[e^{-rT} S_T]
    beta = scalar(_core.estimate_optimal_control_beta(payoffs, control))
    est = _core.estimate_control_variate(payoffs, control, control_mean, beta)
    # Standard error of the adjusted samples, computed on the adjusted values.
    adjusted = [p - beta * (c - control_mean) for p, c in zip(payoffs, control)]
    corr = scalar(_core.estimate_correlation(payoffs, control))
    return scalar(est), summarise(adjusted), beta, corr


def price_stratified(n, seed, s0, k, r, q, sigma, t, call=True):
    """Stratified uniforms pushed through the normal inverse CDF."""
    u = _core.stratified_samples(n, 0.0, 1.0, seed)
    z = [norm_ppf(min(max(v, 1e-12), 1 - 1e-12)) for v in u]
    prices = terminal_prices(z, s0, r, q, sigma, t)
    return summarise(discounted_payoffs(prices, k, r, t, call))


# 5. Importance sampling (deep OTM)

def price_importance(n, seed, shift, s0, k, r, q, sigma, t):
    """Sample z ~ N(shift, 1) and reweight by phi(z) / phi(z - shift)."""
    z = normal_draws(n, seed, mean=shift, sd=1.0)
    target = [float(_core.normal_pdf(v, 0.0, 1.0)) for v in z]
    proposal = [float(_core.normal_pdf(v, shift, 1.0)) for v in z]
    weights = list(_core.calculate_importance_weights(target, proposal))
    prices = terminal_prices(z, s0, r, q, sigma, t)
    payoffs = discounted_payoffs(prices, k, r, t, True)
    est = scalar(_core.estimate_importance_sampling(payoffs, weights))
    ess = float(_core.importance_effective_sample_size(weights))
    wmax = float(_core.importance_max_normalised_weight(weights))
    weighted = [p * w for p, w in zip(payoffs, weights)]
    return est, summarise(weighted), ess, wmax


# 6. Greeks with common random numbers

def greeks_crn(n, seed, s0, k, r, q, sigma, t, h_s=0.5, h_v=0.005):
    z = normal_draws(n, seed)           # same z reused for every bump

    def payoffs(s, v):
        return discounted_payoffs(terminal_prices(z, s, r, q, v, t), k, r, t, True)

    up_s, dn_s = payoffs(s0 + h_s, sigma), payoffs(s0 - h_s, sigma)
    diffs_s = list(_core.common_random_number_differences(up_s, dn_s))
    delta = summarise([d / (2 * h_s) for d in diffs_s])

    up_v, dn_v = payoffs(s0, sigma + h_v), payoffs(s0, sigma - h_v)
    diffs_v = list(_core.common_random_number_differences(up_v, dn_v))
    vega = summarise([d / (2 * h_v) for d in diffs_v])

    # Contrast: independent draws for the two bumps -> much wider interval.
    z2 = normal_draws(n, stream_seed(seed, 99))
    dn_indep = discounted_payoffs(
        terminal_prices(z2, s0 - h_s, r, q, sigma, t), k, r, t, True)
    indep_se = scalar(_core.estimate_standard_error(
        [(a - b) / (2 * h_s) for a, b in zip(up_s, dn_indep)]))
    crn_diff = scalar(_core.estimate_common_random_number_difference(up_s, dn_s))
    return delta, vega, indep_se, crn_diff / (2 * h_s)


# Main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--paths", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    s0, k, r, q, sigma, t = 100.0, 105.0, 0.04, 0.01, 0.25, 1.0
    n, seed = args.paths, args.seed
    banner(f"European options  S0={s0} K={k} r={r} q={q} sigma={sigma} T={t}")

    # 1-2 ----------------------------------------------------------------
    banner("1-2. Plain Monte Carlo vs Black-Scholes")
    rows = []
    for call in (True, False):
        exact = black_scholes(s0, k, r, q, sigma, t, call)
        (est, _), secs = timed(mc_price, n, seed, s0, k, r, q, sigma, t, call)
        rows.append(["call" if call else "put", exact, est.mean, est.se,
                     est.lower, est.upper, est.contains(exact), secs])
    table(["type", "BS", "MC", "se", "ci_lo", "ci_hi", "covers", "sec"], rows)

    # 3 ------------------------------------------------------------------
    banner("3. Put-call parity on simulated prices")
    c, _ = mc_price(n, seed, s0, k, r, q, sigma, t, True)
    p, _ = mc_price(n, seed, s0, k, r, q, sigma, t, False)
    lhs = c.mean - p.mean
    rhs = s0 * math.exp(-q * t) - k * math.exp(-r * t)
    print(f"  C - P = {lhs:.6f}    S e^-qT - K e^-rT = {rhs:.6f}")
    check("parity holds within 3 combined standard errors",
          abs(lhs - rhs) < 3 * math.hypot(c.se, p.se))

    # 4 ------------------------------------------------------------------
    banner("4. Variance reduction (call)")
    exact = black_scholes(s0, k, r, q, sigma, t, True)
    base, _ = mc_price(n, seed, s0, k, r, q, sigma, t, True, parallel=False)
    anti, up, dn = price_antithetic(n, seed, s0, k, r, q, sigma, t)
    cv_val, cv, beta, corr = price_control_variate(n, seed, s0, k, r, q, sigma, t)
    strat = price_stratified(n, seed, s0, k, r, q, sigma, t)
    # Stratified samples are not iid, so the iid standard-error formula is
    # meaningless for them.  Judge it by the spread across independent runs.
    reps = [price_stratified(10_000, stream_seed(seed, i), s0, k, r, q,
                             sigma, t).mean for i in range(30)]
    plain_reps = [mc_price(10_000, stream_seed(seed, 500 + i), s0, k, r, q,
                           sigma, t, True, parallel=False)[0].mean
                  for i in range(30)]
    sd_s = math.sqrt(scalar(_core.estimate_sample_variance(reps)))
    sd_p = math.sqrt(scalar(_core.estimate_sample_variance(plain_reps)))
    table(["method", "price", "se", "abs_error", "var_ratio_vs_plain"], [
        ["plain", base.mean, base.se, abs(base.mean - exact), 1.0],
        ["antithetic", anti.mean, anti.se, abs(anti.mean - exact),
         (anti.se / base.se) ** 2],
        ["control variate", cv.mean, cv.se, abs(cv.mean - exact),
         (cv.se / base.se) ** 2],
        ["stratified", strat.mean, "see below", abs(strat.mean - exact),
         (sd_s / sd_p) ** 2],
    ])
    print(f"  control-variate beta = {beta:.4f}, corr(payoff, S_T) = {corr:.4f}")
    print(f"  engine control-variate estimate = {cv_val:.6f}")
    # Antithetic: n/2 pairs = n payoff evaluations, so its se is directly
    # comparable with the plain estimator's.
    print(f"  corr(payoff(z), payoff(-z)) = "
          f"{scalar(_core.estimate_correlation(up, dn)):.4f} "
          "(negative -> antithetic helps)")
    print(f"  stratified: sd across 30 independent runs of n=10k is "
          f"{sd_s:.5f} vs {sd_p:.5f} for plain ({sd_p / sd_s:.0f}x smaller)")

    # 5 ------------------------------------------------------------------
    banner("5. Importance sampling, deep OTM call (K=170)")
    k_otm = 170.0
    exact_otm = black_scholes(s0, k_otm, r, q, sigma, t, True)
    plain_otm, _ = mc_price(n, seed, s0, k_otm, r, q, sigma, t, True,
                            parallel=False)
    # Shift z so the exercise boundary is near the proposal mean.
    boundary = (math.log(k_otm / s0) - (r - q - 0.5 * sigma ** 2) * t) / (
        sigma * math.sqrt(t))
    rows = [["plain", plain_otm.mean, plain_otm.se,
             abs(plain_otm.mean - exact_otm), "-", "-"]]
    for shift in (0.5 * boundary, boundary, 1.25 * boundary):
        est, summ, ess, wmax = price_importance(
            n, seed, shift, s0, k_otm, r, q, sigma, t)
        rows.append([f"IS shift={shift:.2f}", est, summ.se,
                     abs(est - exact_otm), ess, wmax])
    print(f"  exact = {exact_otm:.6f}, exercise boundary z* = {boundary:.3f}")
    table(["method", "price", "se", "abs_error", "ESS", "max_norm_weight"], rows)

    # 6 ------------------------------------------------------------------
    banner("6. Greeks via common random numbers")
    delta, vega, indep_se, delta_cv = greeks_crn(n, seed, s0, k, r, q, sigma, t)
    ex_d, ex_v = bs_delta(s0, k, r, q, sigma, t), bs_vega(s0, k, r, q, sigma, t)
    table(["greek", "exact", "MC (CRN)", "se", "covers"], [
        ["delta", ex_d, delta.mean, delta.se, delta.contains(ex_d)],
        ["vega", ex_v, vega.mean, vega.se, vega.contains(ex_v)],
    ])
    print(f"  delta se, independent draws = {indep_se:.5f}  vs CRN = "
          f"{delta.se:.5f}  ({indep_se / delta.se:.0f}x reduction)")
    print(f"  engine CRN difference estimator gives delta = {delta_cv:.5f}")

    # 7 ------------------------------------------------------------------
    banner("7. Convergence")
    z = normal_draws(n, seed)
    payoffs = discounted_payoffs(terminal_prices(z, s0, r, q, sigma, t),
                                 k, r, t, True)
    checkpoints = sorted({10 ** e for e in range(2, 6) if 10 ** e <= n} | {n})
    history = _core.convergence_history(payoffs, checkpoints, Z95)
    table(["n", "estimate", "se", "ci_lo", "ci_hi", "abs_err"],
          [[h.sample_size, h.estimate, h.standard_error, h.confidence_lower,
            h.confidence_upper, abs(h.estimate - exact)] for h in history])
    widths = list(_core.confidence_interval_widths(history))
    print("  CI widths:", ", ".join(f"{w:.4f}" for w in widths))

    # Root-mean-square error over replications at each size.
    sizes = [500, 2_000, 8_000, 32_000]
    errors = []
    for size in sizes:
        errs = []
        for rep in range(40):
            est, _ = mc_price(size, stream_seed(seed, 1000 * size + rep),
                              s0, k, r, q, sigma, t, True, parallel=False)
            errs.append((est.mean - exact) ** 2)
        errors.append(math.sqrt(scalar(_core.estimate_mean(errs))))
    rate = scalar(_core.estimate_convergence_rate(sizes, errors))
    _ = _core.error_vs_sample_size(sizes, errors)
    table(["n", "rmse"], list(zip(sizes, errors)))
    print(f"  empirical convergence rate (log-log slope) = {rate:.3f} "
          "(theory: -0.5)")
    check("rate within 0.2 of -0.5", abs(rate + 0.5) < 0.2)

    # 8 ------------------------------------------------------------------
    banner("8. Precision target and repeatability")
    pilot = payoffs[:5_000]
    for hw in (0.10, 0.05, 0.01):
        need = _core.precision_stopping_sample_size(pilot, Z95, hw, 100)
        print(f"  half-width {hw:<5} -> samples required (pilot-based): {need}")
    a, _ = mc_price(50_000, 7, s0, k, r, q, sigma, t, True, parallel=False)
    b, _ = mc_price(50_000, 7, s0, k, r, q, sigma, t, True, parallel=False)
    c2, _ = mc_price(50_000, 8, s0, k, r, q, sigma, t, True, parallel=False)
    check("same seed -> identical result",
          _core.is_repeatable([a.mean], [b.mean], 0.0))
    check("different seed -> different result",
          not _core.is_repeatable([a.mean], [c2.mean], 0.0))
    print()


if __name__ == "__main__":
    main()