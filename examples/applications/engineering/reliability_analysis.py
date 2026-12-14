"""
Reliability engineering: lifetimes, system reliability and failure probability.

Sections
  1. Component lifetimes: Weibull via inverse transform, exponential via the
     native sampler, checked against analytical moments / CDF
  2. Reliability curve R(t), hazard rate and B10 life
  3. System architectures: series, parallel, k-out-of-n (vs exact binomial)
  4. Repairable fleet: failures per year are Poisson (check against the pmf)
  5. Stress-strength failure probability, plain Monte Carlo
  6. The same rare-event probability with importance sampling + diagnostics
  7. Sequential / precision-driven sample size for a failure probability
  8. Warranty analysis: expected claims and cost

Run:  python -m applications.engineering.reliability_analysis
"""

from __future__ import annotations

import argparse
import math
from typing import Callable, List, Sequence

from montecarlo._cpp import _core

from examples.applications.common import (
    Z95, banner, check, scalar, stream_seed, summarise, table,
)


def weibull_inverse_cdf(shape: float, scale: float) -> Callable[[float], float]:
    def f(u: float) -> float:
        u = min(max(u, 1e-15), 1.0 - 1e-15)
        return scale * (-math.log1p(-u)) ** (1.0 / shape)
    return f


def weibull_lifetimes(n: int, shape: float, scale: float, seed: int) -> List[float]:
    return list(_core.inverse_transform_samples(
        n, weibull_inverse_cdf(shape, scale), seed))


def lifetime_matrix(n_systems: int, n_components: int, shape: float,
                    scale: float, seed: int) -> List[List[float]]:
    """One independent stream per component so columns are uncorrelated."""
    cols = [weibull_lifetimes(n_systems, shape, scale, stream_seed(seed, c))
            for c in range(n_components)]
    return [list(row) for row in zip(*cols)]


def kth_largest(row: Sequence[float], k: int) -> float:
    return sorted(row, reverse=True)[k - 1]


def hazard(t: float, shape: float, scale: float) -> float:
    surv = 1.0 - float(_core.weibull_cdf(t, shape, scale))
    return float(_core.weibull_pdf(t, shape, scale)) / surv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=314)
    args = ap.parse_args()
    n, seed = args.samples, args.seed

    shape, scale = 2.2, 8_000.0       # hours; wear-out regime (shape > 1)
    banner(f"Reliability  Weibull(shape={shape}, scale={scale:g} h)  "
           f"samples={n:,}")

    # 1 ------------------------------------------------------------------
    banner("1. Component lifetimes")
    life = weibull_lifetimes(n, shape, scale, seed)
    mom = _core.weibull_moments(shape, scale)
    table(["statistic", "analytical", "simulated"], [
        ["mean life (MTTF)", mom.mean, scalar(_core.estimate_mean(life))],
        ["variance", mom.variance, scalar(_core.estimate_sample_variance(life))],
        ["skewness", mom.skewness, scalar(_core.statistics_skewness(life))],
        ["excess kurtosis", mom.excess_kurtosis,
         scalar(_core.statistics_excess_kurtosis(life))],
    ])
    s = summarise(life)
    check("analytical MTTF inside simulated 95% CI", s.contains(mom.mean))

    # Exponential benchmark: constant hazard (memoryless).
    rate = 1.0 / mom.mean
    expo = list(_core.exponential_samples(n, rate, seed))
    em = _core.exponential_moments(rate)
    print(f"  exponential with equal MTTF: mean {scalar(_core.estimate_mean(expo)):.1f}"
          f" (theory {em.mean:.1f}), sd {scalar(_core.estimate_standard_deviation(expo)):.1f}"
          f" (theory {math.sqrt(em.variance):.1f})")
    print("  Same mean, different spread: Weibull wear-out clusters failures "
          "around the scale, the exponential does not.")

    # 2 ------------------------------------------------------------------
    banner("2. Reliability curve, hazard rate and B10 life")
    rows = []
    for t in (1000, 2500, 5000, 8000, 12000, 16000):
        emp = scalar(_core.estimate_probability_of_event([x > t for x in life]))
        exact = 1.0 - float(_core.weibull_cdf(t, shape, scale))
        se = math.sqrt(exact * (1 - exact) / n)
        rows.append([t, exact, emp, se, hazard(t, shape, scale),
                     abs(emp - exact) < 3 * se])
    table(["t (h)", "R(t) exact", "R(t) sim", "se", "hazard", "within_3se"], rows)
    check("hazard strictly increasing (wear-out)",
          all(hazard(a, shape, scale) < hazard(b, shape, scale)
              for a, b in ((1000, 2000), (4000, 8000), (9000, 15000))))
    b10_exact = scale * (-math.log(0.9)) ** (1 / shape)
    b10_sim = scalar(_core.estimate_quantile(life, 0.10))
    reps = [scalar(_core.estimate_quantile(
        weibull_lifetimes(5000, shape, scale, stream_seed(seed, 500 + i)), 0.10))
        for i in range(40)]
    spread = scalar(_core.estimate_standard_deviation(reps))
    print(f"  B10 life: exact {b10_exact:.1f} h, simulated {b10_sim:.1f} h; "
          f"with only 5,000 units the estimate has sd {spread:.1f} h")
    q50 = scalar(_core.estimate_median(life))
    print(f"  median life {q50:.1f} h (exact {scale * math.log(2) ** (1 / shape):.1f})")

    # 3 ------------------------------------------------------------------
    banner("3. System architectures at mission time t = 5000 h")
    t_mission = 5000.0
    n_sys, comps = n // 2, 5
    mat = lifetime_matrix(n_sys, comps, shape, scale, stream_seed(seed, 3))
    r_comp = 1.0 - float(_core.weibull_cdf(t_mission, shape, scale))

    def sim_rel(fn: Callable[[Sequence[float]], float]) -> float:
        return scalar(_core.estimate_probability_of_event(
            [fn(row) > t_mission for row in mat]))

    rows = []
    r_series = r_comp ** comps
    r_par = 1.0 - (1.0 - r_comp) ** comps
    rows.append(["series (all 5 needed)", r_series, sim_rel(min)])
    rows.append(["parallel (any 1 enough)", r_par, sim_rel(max)])
    for k in (2, 3, 4):
        # k-out-of-5 works if at least k components survive.
        exact = 1.0 - float(_core.binomial_cdf(k - 1, comps, r_comp))
        rows.append([f"{k}-out-of-5", exact,
                     sim_rel(lambda row, k=k: kth_largest(row, k))])
    table(["architecture", "exact R", "simulated R"], rows)
    check("simulation within 0.005 of exact for every architecture",
          all(abs(a - b) < 0.005 for _, a, b in rows))
    series_life = [min(row) for row in mat]
    par_life = [max(row) for row in mat]
    print(f"  mean system life  series {scalar(_core.estimate_mean(series_life)):.0f} h"
          f"  |  single component {mom.mean:.0f} h"
          f"  |  parallel {scalar(_core.estimate_mean(par_life)):.0f} h")

    # 4 ------------------------------------------------------------------
    banner("4. Fleet failures: counts per year")
    fleet_rate = 3.2                       # expected failures / year
    counts = list(_core.poisson_samples(100_000, fleet_rate, seed))
    pm = _core.poisson_moments(fleet_rate)
    print(f"  mean {scalar(_core.estimate_mean([float(c) for c in counts])):.3f}"
          f" (theory {pm.mean:.3f}),  variance "
          f"{scalar(_core.estimate_sample_variance([float(c) for c in counts])):.3f}"
          f" (theory {pm.variance:.3f})")
    rows = []
    for k in range(0, 9):
        emp = sum(1 for c in counts if c == k) / len(counts)
        rows.append([k, float(_core.poisson_pmf(k, fleet_rate)), emp])
    table(["failures/year", "poisson pmf", "simulated freq"], rows)
    spares = 6
    print(f"  P(more than {spares} failures in a year) = "
          f"{1 - float(_core.poisson_cdf(spares, fleet_rate)):.4f}")

    # 5 ------------------------------------------------------------------
    banner("5. Stress-strength failure probability (plain Monte Carlo)")
    # Strength ~ Lognormal, load ~ Normal; failure when load > strength.
    s_mu, s_sd = math.log(500.0), 0.08        # strength (MPa)
    l_mu, l_sd = 300.0, 40.0                  # load (MPa)
    # g = ln(strength) - ln(load) is not normal, so use a reference value from
    # a very large run of the engine's own CDFs via numerical integration.
    def ref_failure() -> float:
        total, steps = 0.0, 4000
        lo, hi = l_mu - 8 * l_sd, l_mu + 8 * l_sd
        h = (hi - lo) / steps
        for i in range(steps + 1):
            x = lo + i * h
            w = 0.5 if i in (0, steps) else 1.0
            fx = float(_core.normal_pdf(x, l_mu, l_sd))
            cx = float(_core.lognormal_cdf(x, s_mu, s_sd)) if x > 0 else 0.0
            total += w * fx * cx
        return total * h
    p_ref = ref_failure()
    print(f"  reference P(fail) by quadrature = {p_ref:.3e}")
    n5 = n
    loads = list(_core.normal_samples(n5, l_mu, l_sd, stream_seed(seed, 51)))
    strengths = [math.exp(v) for v in _core.normal_samples(
        n5, s_mu, s_sd, stream_seed(seed, 52))]
    fails = [ld > st for ld, st in zip(loads, strengths)]
    p_plain = scalar(_core.estimate_probability_of_event(fails))
    se_plain = math.sqrt(max(p_plain * (1 - p_plain), 1e-300) / n5)
    print(f"  plain MC: P(fail) = {p_plain:.3e}  (se {se_plain:.1e}, "
          f"{sum(fails)} failures in {n5:,} trials)")
    print("  With few observed failures the relative error is huge, which is "
          "what motivates importance sampling.")

    # 6 ------------------------------------------------------------------
    banner("6. Importance sampling for the same probability")
    shifts = [l_mu + c * l_sd for c in (0.0, 1.0, 2.0, 3.0, 4.0)]
    rows = []
    for loc in shifts:
        ld = list(_core.normal_samples(n5, loc, l_sd, stream_seed(seed, 61)))
        stg = [math.exp(v) for v in _core.normal_samples(
            n5, s_mu, s_sd, stream_seed(seed, 52))]
        target = [float(_core.normal_pdf(x, l_mu, l_sd)) for x in ld]
        proposal = [float(_core.normal_pdf(x, loc, l_sd)) for x in ld]
        w = list(_core.calculate_importance_weights(target, proposal))
        ind = [1.0 if a > b else 0.0 for a, b in zip(ld, stg)]
        est = scalar(_core.estimate_importance_sampling(ind, w))
        weighted = [i * wi for i, wi in zip(ind, w)]
        sm = summarise(weighted)
        ess = float(_core.importance_effective_sample_size(w))
        rows.append([f"{loc:.0f}", est, sm.se,
                     sm.se / est if est > 0 else float("inf"), ess,
                     abs(est - p_ref) / p_ref])
    table(["proposal mean", "estimate", "se", "rel. se", "ESS", "rel. error"],
          rows)
    print(f"  reference {p_ref:.3e}.  Shifting the load distribution towards "
          "the failure region cuts the relative standard error several-fold;")
    print("  too large a shift collapses the effective sample size (a few "
          "huge weights), so ESS is the thing to watch.")
    best = min(rows, key=lambda r: r[3])
    check(f"best proposal (mean {best[0]}) within 5% of reference",
          best[5] < 0.05)

    # 7 ------------------------------------------------------------------
    banner("7. Sample size needed for a target precision")
    pilot_loc = l_mu + 3.0 * l_sd
    ld = list(_core.normal_samples(20_000, pilot_loc, l_sd, stream_seed(seed, 71)))
    stg = [math.exp(v) for v in _core.normal_samples(
        20_000, s_mu, s_sd, stream_seed(seed, 72))]
    w = list(_core.calculate_importance_weights(
        [float(_core.normal_pdf(x, l_mu, l_sd)) for x in ld],
        [float(_core.normal_pdf(x, pilot_loc, l_sd)) for x in ld]))
    pilot = [(1.0 if a > b else 0.0) * wi for a, b, wi in zip(ld, stg, w)]
    est = scalar(_core.estimate_mean(pilot))
    for rel in (0.20, 0.10, 0.05, 0.01):
        need = _core.precision_stopping_sample_size(
            pilot, Z95, rel * est, 100)
        print(f"  {rel:>5.0%} relative half-width -> about {need:,} "
              "importance-sampled trials")

    # 8 ------------------------------------------------------------------
    banner("8. Warranty analysis (12-month warranty, 10,000 units sold)")
    warranty_h = 2000.0
    units, cost = 10_000, 180.0
    p_fail = float(_core.weibull_cdf(warranty_h, shape, scale))
    sim_claims = []
    for i in range(300):
        batch = weibull_lifetimes(units, shape, scale, stream_seed(seed, 8000 + i))
        sim_claims.append(float(sum(1 for x in batch if x <= warranty_h)))
    cs = summarise(sim_claims)
    mom_b = _core.binomial_moments(units, p_fail)
    print(f"  P(fail within warranty) = {p_fail:.4f}")
    table(["quantity", "binomial theory", "simulated"], [
        ["expected claims", mom_b.mean, cs.mean],
        ["claims variance", mom_b.variance,
         scalar(_core.estimate_sample_variance(sim_claims))],
        ["expected cost", mom_b.mean * cost, cs.mean * cost],
        ["95th percentile cost", "-",
         scalar(_core.estimate_quantile(sim_claims, 0.95)) * cost],
    ])
    check("simulated claims inside 95% CI of theory", cs.contains(mom_b.mean))
    print()


if __name__ == "__main__":
    main()
