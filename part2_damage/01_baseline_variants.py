"""Step 1: set up a fair baseline before adding damage.

Uses Part 1's best structure (dynamic bound drug + Hill killing) and asks two questions:
  (1) Does the fitting start point matter?  t = 0 (Part 1)  vs  first post-dose image (~24 h, paper)
  (2) How much of the fit depends on nine free carrying capacities?

Variants (all scored on the same 175 points, t > 0):
  G1       start t = 0,   nine free θ          (Part 1 as published, refitted in Python)
  P-free   start ~24 h,   nine free θ          <- reference for the damage models
  P-box    start ~24 h,   nine θ within 0.7-1.3 x control θ (paper's Supplement bounds)
  P-col    start ~24 h,   one θ per experiment (6 h, 12 h, 24 h)
  P-one    start ~24 h,   one shared fitted θ
  T0-fixed start t = 0,   θ fixed at control value (checks the ~24 h residuals)
  P-fixed  start ~24 h,   θ fixed at control value (same as damage model B0)

Needs Part 1's parameters (results/pk-pd/parameters.csv) only as starting values.
Output: results/dna-damage/baseline_variants.json
Usage:  python 01_baseline_variants.py [--variants P-free,G1] [--quick]
"""
import argparse
import numpy as np
from scipy.optimize import least_squares
import core

ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="G1,P-free,P-box,P-col,P-one,T0-fixed,P-fixed")
ap.add_argument("--quick", action="store_true", help="tiny run to test the code, not real results")
args = ap.parse_args()

panels = core.load_panels()
M = core.n_scored(panels)
dp = core.load_part1_params()
base = np.array([dp.kp, dp.Kmax, dp.Khalf, dp.n, dp.kBF])
th9 = np.array([dp[f"theta_{p}"] for p in core.PANELS])
lo5 = np.array([1e-4, 1e-6, 1e-3, 0.2, 1e-7])
hi5 = np.array([0.12, 1.0, 1e7, 8.0, 10.0])
TC = core.THETA_CONTROL

# name: (start index, θ mode, initial values, lower, upper, list of start multipliers for the 5 shared params)
mult3 = [[1, 1, 1, 1, 1], [1, 1.3, 1.5, 0.8, 0.7], [1, 0.8, 0.6, 1.3, 1.5]]
multF = [[1, 1, 1, 1, 1], [1, 1.5, 1.5, 0.6, 0.7], [1.2, 0.7, 0.7, 1.3, 1.4]]
VARIANTS = {
    "G1":       (0, "nine",  np.r_[base, th9], np.r_[lo5, [100] * 9], np.r_[hi5, [1e8] * 9], mult3),
    "P-free":   (1, "nine",  np.r_[base, th9], np.r_[lo5, [100] * 9], np.r_[hi5, [1e8] * 9], mult3),
    "P-box":    (1, "nine",  np.r_[base, np.clip(th9, .7 * TC * 1.001, 1.3 * TC * .999)],
                 np.r_[lo5, [.7 * TC] * 9], np.r_[hi5, [1.3 * TC] * 9], mult3),
    "P-col":    (1, "col",   np.r_[base, [3.4e4, 3.3e4, 3.0e4]], np.r_[lo5, [100] * 3], np.r_[hi5, [1e8] * 3], mult3),
    "P-one":    (1, "one",   np.r_[base, TC], np.r_[lo5, [100]], np.r_[hi5, [1e8]], mult3),
    "T0-fixed": (0, "fixed", base, lo5, hi5, multF),
    "P-fixed":  (1, "fixed", base, lo5, hi5, multF),
}


def thetas(v, mode):
    """θ for each of the nine panels from the parameter vector."""
    if mode == "fixed":
        return np.full(9, TC)
    if mode == "one":
        return np.full(9, v[5])
    if mode == "col":                      # panels are ordered a..i; a,d,g = 6 h, b,e,h = 12 h, c,f,i = 24 h
        return np.array([v[5 + i % 3] for i in range(9)])
    return v[5:]


def resid(x, start, mode):
    v = np.exp(x)
    p = dict(zip(core.BASE_PARAMS, v[:5]))
    th = dict(zip(core.PANELS, thetas(v, mode)))
    return core.scaled_residuals(
        panels, lambda c, tt, s: core.simulate("B0", p, c, tt, s, theta=th[c["panel"]], track_u=False), start)


results = {}
for name in args.variants.split(","):
    start, mode, x0, lo, hi, mults = VARIANTS[name]
    best = None
    for f in (mults[:1] if args.quick else mults):
        s0 = np.clip(x0 * np.r_[f, np.ones(len(x0) - 5)], lo * 1.0001, hi * 0.9999)
        r = least_squares(resid, np.log(s0), args=(start, mode), bounds=(np.log(lo), np.log(hi)),
                          diff_step=1e-4, max_nfev=3 if args.quick else 300, xtol=1e-9, ftol=1e-10)
        if best is None or r.cost < best.cost:
            best = r
    v = np.exp(best.x)
    rr = best.fun
    sse = float(np.sum(rr ** 2))
    th = thetas(v, mode)
    out = dict(SSE=sse, n_points=int(len(rr)), n_free=int(len(v)), start_index=start, theta_mode=mode,
               AICc=core.aicc(sse, len(v), M), per_panel=core.per_panel_sse(panels, rr),
               theta=dict(zip(core.PANELS, map(float, th))),
               **dict(zip(core.BASE_PARAMS, map(float, v[:5]))))
    if start == 0:   # prediction error at the first post-dose image (~24 h), in cells
        out["residual_24h_cells"] = {}
        k = 0
        for c in panels:
            out["residual_24h_cells"][c["panel"]] = float(rr[k] * c["scale"])
            k += int((c["t"] > 0).sum())
    results[name] = out
    print(f"{name:9s} SSE={sse:.4f}  q={len(v)}  kp={v[0]:.4f} Kmax={v[1]:.4f} Khalf={v[2]:.2f} "
          f"n={v[3]:.2f} kBF={v[4]:.5f}", flush=True)
    print("          theta:", " ".join(f"{p}:{t / 1e3:.1f}k" for p, t in zip(core.PANELS, th)))
    if start == 0:
        print("          ~24 h residual (cells):",
              " ".join(f"{p}:{e:+.0f}" for p, e in out["residual_24h_cells"].items()))

old = {}
try:
    old = core.load_json("baseline_variants.json")
except FileNotFoundError:
    pass
old.update(results)
print("saved", core.save_json(old, "baseline_variants.json"))
