"""
Particle diffusion and transport.

Sections
  1. Particle transport with drift + diffusion: mean and variance vs time, and
     detection of the engine's diffusion-coefficient convention
  2. Mean squared displacement (MSD) and the effective diffusion coefficient
  3. Position distribution at a fixed time vs the Gaussian solution
  4. Lattice random walks: 1-D (biased and unbiased) and d-dimensional MSD
  5. First-passage: absorbing barrier hitting probability and time
  6. Ornstein-Uhlenbeck (confined diffusion) via the SDE simulators
  7. Ensemble convergence: MSD error vs number of particles
  8. Scaling with dimension and step size

Run:  python -m applications.engineering.particle_diffusion
"""

from __future__ import annotations

import argparse
import math
from typing import List, Sequence

from montecarlo._cpp import _core

from examples.applications.common import (
    banner, check, norm_cdf, path_values, scalar, sde_callback, stream_seed,
    summarise, table, timed,
)


def transport_options(x0, drift, diffusion, dt):
    o = _core.ParticleTransportOptions()
    o.initial_position = [x0]
    o.drift = [drift]
    o.diffusion = diffusion
    o.time_step = dt
    return o


def positions(path) -> List[float]:
    return [float(position[0]) for position in path_values(path)]


def ensemble(n, steps, seed, x0, drift, diffusion, dt) -> List[List[float]]:
    paths = _core.simulate_particle_transport_batch(
        n, steps, seed, transport_options(x0, drift, diffusion, dt))
    return [positions(p) for p in paths]


def column(paths: Sequence[Sequence[float]], j: int) -> List[float]:
    return [p[j] for p in paths]


def variance_at(paths, j) -> float:
    return scalar(_core.estimate_sample_variance(column(paths, j)))


def fit_slope_through_origin(ts: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope for y = a t (no intercept)."""
    return sum(t * y for t, y in zip(ts, ys)) / sum(t * t for t in ts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--particles", type=int, default=20_000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2718)
    args = ap.parse_args()

    n, steps, seed = args.particles, args.steps, args.seed
    x0, drift, D, dt = 0.0, 0.5, 0.8, 0.01
    horizon = steps * dt
    banner(f"Particle diffusion  drift={drift} D={D} dt={dt} "
           f"particles={n:,} steps={steps}")

    # 1 ------------------------------------------------------------------
    banner("1. Particle transport: moments vs time")
    paths, secs = timed(ensemble, n, steps, seed, x0, drift, D, dt)
    print(f"  {n:,} particles x {steps} steps in {secs:.3f}s")
    check("paths start at x0", all(abs(p[0] - x0) < 1e-12 for p in paths))
    idx = [steps // 8, steps // 4, steps // 2, 3 * steps // 4, steps]
    ts = [j * dt for j in idx]
    means = [scalar(_core.estimate_mean(column(paths, j))) for j in idx]
    variances = [variance_at(paths, j) for j in idx]
    table(["t", "mean sim", "mean theory x0+v t", "var sim"],
          [[t, m, x0 + drift * t, v] for t, m, v in zip(ts, means, variances)])

    slope = fit_slope_through_origin(ts, variances)
    cand_2d, cand_sig = 2.0 * D, D * D
    print(f"  var(t) slope = {slope:.4f}")
    print(f"    convention A, var = 2 D t:    expects {cand_2d:.4f}")
    print(f"    convention B, var = D^2 t:    expects {cand_sig:.4f} "
          "(diffusion treated as a volatility)")
    if abs(slope - cand_2d) < abs(slope - cand_sig):
        convention, d_eff = "A", D
    else:
        convention, d_eff = "B", D * D / 2.0
    print(f"  -> the engine uses convention {convention}; "
          f"effective D_eff = {d_eff:.4f}")
    sigma2 = 2.0 * d_eff                    # variance rate used below

    # 2 ------------------------------------------------------------------
    banner("2. Mean squared displacement (drift removed)")
    rows = []
    msd_t, msd_v = [], []
    for j in range(steps // 10, steps + 1, steps // 10):
        disp = [p[j] - p[0] - drift * j * dt for p in paths]
        msd = scalar(_core.estimate_mean([d * d for d in disp]))
        rows.append([j * dt, msd, sigma2 * j * dt, msd / (sigma2 * j * dt)])
        msd_t.append(j * dt)
        msd_v.append(msd)
    table(["t", "MSD sim", "2 D_eff t", "ratio"], rows)
    d_hat = fit_slope_through_origin(msd_t, msd_v) / 2.0
    print(f"  D_eff estimated from MSD slope = {d_hat:.4f} (target {d_eff:.4f})")
    check("recovered D within 3%", abs(d_hat / d_eff - 1.0) < 0.03)
    # Without removing drift, MSD gains a ballistic v^2 t^2 term.
    raw = [scalar(_core.estimate_mean([(p[j] - p[0]) ** 2 for p in paths]))
           for j in (steps // 2, steps)]
    th = [sigma2 * j * dt + (drift * j * dt) ** 2 for j in (steps // 2, steps)]
    print(f"  raw MSD (drift kept): {raw[0]:.3f}/{raw[1]:.3f}, theory "
          f"{th[0]:.3f}/{th[1]:.3f}  (diffusive + ballistic terms)")

    # 3 ------------------------------------------------------------------
    banner("3. Position distribution at the final time")
    xt = column(paths, steps)
    mean_t, sd_t = x0 + drift * horizon, math.sqrt(sigma2 * horizon)
    mom = _core.normal_moments(mean_t, sd_t)
    table(["statistic", "Gaussian theory", "simulated"], [
        ["mean", mom.mean, scalar(_core.estimate_mean(xt))],
        ["variance", mom.variance, scalar(_core.estimate_sample_variance(xt))],
        ["skewness", mom.skewness, scalar(_core.statistics_skewness(xt))],
        ["excess kurtosis", mom.excess_kurtosis,
         scalar(_core.statistics_excess_kurtosis(xt))],
    ])
    rows = []
    for x in (mean_t - 2 * sd_t, mean_t - sd_t, mean_t, mean_t + sd_t,
              mean_t + 2 * sd_t):
        emp = scalar(_core.estimate_probability_of_event([v <= x for v in xt]))
        th_ = float(_core.normal_cdf(x, mean_t, sd_t))
        rows.append([x, th_, emp, abs(emp - th_)])
    table(["x", "theory CDF", "empirical CDF", "abs diff"], rows)
    print(f"  max CDF deviation = {max(r[3] for r in rows):.4f} "
          f"(expected ~ {1 / math.sqrt(n):.4f} sampling noise)")
    hist = [0] * 12
    lo, hi = mean_t - 3 * sd_t, mean_t + 3 * sd_t
    for v in xt:
        if lo <= v < hi:
            hist[int((v - lo) / (hi - lo) * 12)] += 1
    peak = max(hist)
    print("  histogram of final positions:")
    for b, c in enumerate(hist):
        left = lo + b * (hi - lo) / 12
        print(f"   {left:+7.2f} | {'#' * int(50 * c / peak)}")

    # 4 ------------------------------------------------------------------
    banner("4. Lattice random walks")
    ro = _core.RandomWalkOptions()
    ro.initial_position, ro.step_size, ro.probability_up = 0.0, 1.0, 0.5
    walks = _core.simulate_random_walk_1d_batch(n, steps, seed, ro)
    ends = [path_values(w)[-1] for w in walks]
    print(f"  unbiased 1-D walk, {steps} steps: mean "
          f"{scalar(_core.estimate_mean(ends)):+.3f} (0), variance "
          f"{scalar(_core.estimate_sample_variance(ends)):.1f} ({steps})")
    ro.probability_up = 0.6
    biased = [path_values(w)[-1] for w in
              _core.simulate_random_walk_1d_batch(n, steps, seed, ro)]
    print(f"  biased p_up=0.6:                 mean "
          f"{scalar(_core.estimate_mean(biased)):+.2f} ({steps * 0.2:.0f}), "
          f"variance {scalar(_core.estimate_sample_variance(biased)):.1f} "
          f"({steps * (1 - 0.2 ** 2):.1f})")

    rows = []
    for dim in (1, 2, 3, 5):
        batch = _core.simulate_random_walk_multidimensional_batch(
            4000, steps, dim, stream_seed(seed, dim))
        msd = []
        for w in batch:
            last = list(w[-1]) if not hasattr(w, "positions") else list(
                w.positions[-1])
            msd.append(sum(c * c for c in last))
        val = scalar(_core.estimate_mean(msd))
        rows.append([dim, val, val / steps, val / (dim * steps)])
    table(["dimension", "MSD after N steps", "MSD / N", "MSD / (d N)"], rows)
    ratios = [r[2] for r in rows]
    if all(abs(r[3] - 1.0) < 0.06 for r in rows):
        print("  MSD/N grows like d: every axis takes an independent "
              "+-step_size step each step (MSD = d N step^2).")
    elif all(abs(r - 1.0) < 0.06 for r in ratios):
        print("  MSD/N is 1 for every d: each step moves a total distance "
              "step_size in one random direction (MSD = N step^2).")
    else:
        print("  MSD/N follows neither d N nor N exactly; inspect the table.")

    # 5 ------------------------------------------------------------------
    banner("5. First passage to an absorbing barrier")
    barrier = 2.0
    first_times, hit = [], 0
    for p in paths:
        for j, x in enumerate(p):
            if x >= barrier:
                first_times.append(j * dt)
                hit += 1
                break
    # Continuous-time hitting probability for drifted Brownian motion.
    t_end = horizon
    v, s2 = drift, sigma2
    sd = math.sqrt(s2 * t_end)
    p_exact = (1.0 - norm_cdf((barrier - v * t_end) / sd)
               + math.exp(2 * v * barrier / s2)
               * norm_cdf((-barrier - v * t_end) / sd))
    p_hit = scalar(_core.estimate_probability_of_event(
        [True] * hit + [False] * (n - hit)))
    se = math.sqrt(p_hit * (1 - p_hit) / n)
    print(f"  P(reach x={barrier:g} within t={t_end:g}): simulated {p_hit:.4f} "
          f"(se {se:.4f}), continuous theory {p_exact:.4f}")
    print("  Discrete time steps miss excursions between samples, so the "
          "simulated value is a little low.")
    if first_times:
        ft = summarise(first_times)
        print(f"  mean first-passage time (given hit before T) = {ft.mean:.3f} "
              f"(se {ft.se:.3f}), median "
              f"{scalar(_core.estimate_median(first_times)):.3f}, 90th pct "
              f"{scalar(_core.estimate_quantile(first_times, 0.9)):.3f}")
        print(f"  unconditional mean passage time = barrier/drift = "
              f"{barrier / drift:.3f}  (longer: conditioning on hitting "
              "before T truncates the tail)")
    check("simulated hit probability <= continuous theory + 3 se",
          p_hit <= p_exact + 3 * se)

    # 6 ------------------------------------------------------------------
    banner("6. Confined diffusion: Ornstein-Uhlenbeck via SDE solvers")
    theta, mu_ou, sig = 1.5, 1.0, 0.7
    drift_fn = sde_callback(lambda t, x: theta * (mu_ou - x))
    diff_fn = sde_callback(lambda t, x: sig)
    zero_fn = sde_callback(lambda t, x: 0.0)
    T_ou, m, st = 6.0, 3000, 300
    ou = _core.simulate_sde_euler_maruyama_batch(
        m, st, seed, 3.0, T_ou, drift_fn, diff_fn)
    final = [path_values(p)[-1] for p in ou]
    stat_var = sig ** 2 / (2 * theta)
    mean_T = mu_ou + (3.0 - mu_ou) * math.exp(-theta * T_ou)
    var_T = stat_var * (1 - math.exp(-2 * theta * T_ou))
    table(["statistic", "exact at T", "Euler-Maruyama"], [
        ["mean", mean_T, scalar(_core.estimate_mean(final))],
        ["variance", var_T, scalar(_core.estimate_sample_variance(final))],
    ])
    mil = [path_values(_core.simulate_sde_milstein(
        st, stream_seed(seed, 600 + i), 3.0, T_ou, drift_fn, diff_fn,
        zero_fn))[-1] for i in range(1000)]
    print(f"  Milstein (additive noise -> identical to Euler): mean "
          f"{scalar(_core.estimate_mean(mil)):.4f}, var "
          f"{scalar(_core.estimate_sample_variance(mil)):.4f}")
    print(f"  stationary variance sigma^2/(2 theta) = {stat_var:.4f}: the "
          "particle is trapped in a well of width ~"
          f"{math.sqrt(stat_var):.3f}, unlike free diffusion whose spread "
          "grows without bound.")
    # Decay of the initial displacement along time.
    p_idx = [0, st // 6, st // 3, st // 2, st]
    ou_t = ou[0].times
    table(["t", "E[X_t] exact", "E[X_t] sim"],
          [[ou_t[j], mu_ou + (3.0 - mu_ou) * math.exp(-theta * ou_t[j]),
            scalar(_core.estimate_mean([path_values(p)[j] for p in ou]))]
           for j in p_idx])

    # 7 ------------------------------------------------------------------
    banner("7. Ensemble convergence of the diffusion estimate")
    sizes = [100, 400, 1600, 6400]
    errs = []
    for size in sizes:
        e = []
        for rep in range(25):
            sub = ensemble(size, 50, stream_seed(seed, 7000 + size + rep),
                           x0, 0.0, D, dt)
            msd = scalar(_core.estimate_mean([p[-1] ** 2 for p in sub]))
            e.append((msd / (50 * dt) / 2.0 - d_eff) ** 2)
        errs.append(math.sqrt(scalar(_core.estimate_mean(e))))
    table(["particles", "rmse of D estimate"], list(zip(sizes, errs)))
    rate = scalar(_core.estimate_convergence_rate(sizes, errs))
    print(f"  empirical rate {rate:.3f} (theory -0.5)")
    check("rate within 0.25 of -0.5", abs(rate + 0.5) < 0.25)

    # 8 ------------------------------------------------------------------
    banner("8. Scaling with diffusivity and time step")
    rows = []
    for d_try in (0.1, 0.4, 0.8, 1.6, 3.2):
        sub = ensemble(6000, 100, stream_seed(seed, int(d_try * 100)),
                       0.0, 0.0, d_try, dt)
        var = variance_at(sub, 100)
        rows.append([d_try, var, var / (100 * dt)])
    table(["D input", "var(T)", "var / T"], rows)
    table(["D input", "var/(T D)", "var/(T D^2)"],
          [[r[0], r[2] / r[0], r[2] / r[0] ** 2] for r in rows])
    print("  The constant column identifies the scaling: var/(T D) constant "
          "means var = 2 D T; var/(T D^2) constant means var = D^2 T.")
    rows = []
    for dt_try in (0.1, 0.05, 0.02, 0.01):
        st_try = int(round(2.0 / dt_try))
        sub = ensemble(6000, st_try, stream_seed(seed, 900 + st_try), 0.0,
                       drift, D, dt_try)
        rows.append([dt_try, st_try, variance_at(sub, st_try),
                     scalar(_core.estimate_mean(column(sub, st_try)))])
    table(["dt", "steps", "var at T=2", "mean at T=2"], rows)
    print(f"  Exact: var = {sigma2 * 2.0:.3f}, mean = {drift * 2.0:.3f}. "
          "Free diffusion should show no time-step bias if increments are "
          "sampled exactly (a flat column above).\n")


if __name__ == "__main__":
    main()
