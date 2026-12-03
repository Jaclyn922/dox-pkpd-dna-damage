"""Step 4: fit the damage models with ONE shared carrying capacity.

Shared set-up (agreed between Part 1 and Part 2):
  * PK runs from dosing (t = 0); the cell number is reset to the observed count at the first
    post-dose image (~24 h) and fitted from there (175 scored points)
  * θ fixed at the untreated-control value 3.81e4 for all nine conditions
  * k_p fitted in every model
Models (equations in core.py):
  B0  no damage                     U1  linear irreversible damage
  U2  threshold irreversible damage C1  damage-reduced carrying capacity
  S1  space-occupying arrested cells
Robustness options: --theta shared (fit one θ) or --theta per_experiment (one θ per 6/12/24 h experiment).

Output: results/dna-damage/damage_<model>[_<theta>].json
Usage:  python 04_damage_models.py --models B0,U1,U2,S1,C1 [--theta fixed] [--starts 4] [--quick]
Each model takes a few minutes; models can be run in parallel in separate terminals.
"""
import argparse
import numpy as np
from scipy.optimize import least_squares
import core

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="B0,U1,U2,S1,C1")
ap.add_argument("--theta", default="fixed", choices=["fixed", "shared", "per_experiment"])
ap.add_argument("--starts", type=int, default=4, help="number of starting points (first one is the default guess)")
ap.add_argument("--quick", action="store_true", help="tiny run to test the code, not real results")
args = ap.parse_args()

panels = core.load_panels()
M = core.n_scored(panels)

# lower bound, upper bound, initial value for each parameter
BOUNDS = {
    "kp": (1e-4, 0.12, 0.04), "Kmax": (1e-6, 1, 0.045), "Khalf": (1e-2, 1e5, 32), "n": (0.3, 8, 1.0),
    "kBF": (1e-5, 1, 0.0041),
    "g": (1e-12, 1, 1e-5),                                         # U1
    "Gmax": (1e-6, 0.2, 0.01), "KU": (1e-2, 1e6, 50), "m": (0.3, 10, 2),     # U2 (C1 uses KU, m too)
    "phi": (1e-3, 0.99, 0.35),                                     # C1
    "s": (1e-4, 100, 1.0), "w": (0.05, 20, 2.0), "d": (1e-6, 1, 1e-3),   # S1
}
SPECIAL_INIT = {"C1": {"KU": 15, "m": 3}, "S1": {"Kmax": 0.03}}
THETA_EXTRA = {"fixed": [], "shared": ["theta"], "per_experiment": ["theta6", "theta12", "theta24"]}
THETA_BOUNDS = {"theta": (5e3, 2e5, 3.3e4), "theta6": (5e3, 2e5, 3.4e4), "theta12": (5e3, 2e5, 3.3e4),
                "theta24": (5e3, 2e5, 3.0e4)}


def panel_theta(p, c):
    if args.theta == "shared":
        return p["theta"]
    if args.theta == "per_experiment":
        return p[f"theta{int(c['wash'])}"]
    return core.THETA_CONTROL


def resid(x, model, names):
    p = dict(zip(names, np.exp(x)))
    return core.scaled_residuals(panels, lambda c, tt, s: core.simulate(model, p, c, tt, s, theta=panel_theta(p, c)))


ref_aicc = None
try:
    ref = core.load_json("baseline_variants.json")["P-free"]
    ref_aicc = core.aicc(ref["SSE"], ref["n_free"], M)
except (FileNotFoundError, KeyError):
    print("note: run 01_baseline_variants.py first to also report ΔAICc against the nine-θ reference")

for model in args.models.split(","):
    names = core.DAMAGE_PARAMS[model] + THETA_EXTRA[args.theta]
    spec = {**BOUNDS, **THETA_BOUNDS}
    lo = np.log([spec[k][0] for k in names])
    hi = np.log([spec[k][1] for k in names])
    x0 = np.log([SPECIAL_INIT.get(model, {}).get(k, spec[k][2]) for k in names])
    rng = np.random.default_rng(7)                    # same random starts every time a model is run
    best = None
    for k in range(1 if args.quick else args.starts):
        s0 = x0 if k == 0 else x0 + rng.normal(0, 0.7, len(x0))
        s0 = np.clip(s0, lo + 1e-3, hi - 1e-3)
        try:
            r = least_squares(resid, s0, args=(model, names), bounds=(lo, hi), diff_step=1e-4,
                              max_nfev=3 if args.quick else 250)
        except Exception as e:
            print(f"  {model} start {k} failed: {e}", flush=True)
            continue
        print(f"  {model} start {k}: SSE={2 * r.cost:.4f}", flush=True)
        if best is None or r.cost < best.cost:
            best = r
    v = np.exp(best.x)
    rr = best.fun
    sse = float(np.sum(rr ** 2))
    a = core.aicc(sse, len(v), M)
    at_bound = [nm for nm, xx, l, h in zip(names, best.x, lo, hi) if xx - l < 0.01 or h - xx < 0.01]
    out = dict(model=model, theta_mode=args.theta, SSE=sse, q=len(v), n_points=M, AICc=a,
               dAICc_vs_nine_theta=None if ref_aicc is None else a - ref_aicc,
               params=dict(zip(names, map(float, v))), at_bound=at_bound,
               per_panel=core.per_panel_sse(panels, rr))
    suffix = "" if args.theta == "fixed" else f"_{args.theta}"
    path = core.save_json(out, f"damage_{model}{suffix}.json")
    print(f"{model}: SSE={sse:.4f}  q={len(v)}  AICc={a:.1f}  at bound: {at_bound or 'none'}")
    print("   ", "  ".join(f"{n}={x:.4g}" for n, x in zip(names, v)))
    print("    saved", path, flush=True)
