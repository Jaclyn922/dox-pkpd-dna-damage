"""Step 2: test the quasi-steady-state (QSS) simplification suggested in our professor meeting.

QSS assumes C_F and C_B equilibrate instantly, so C_B = alpha*C_E. Because C_E drops to 0 at
washout, killing stops immediately: the model has no memory.
    dN/dt = k_p*N*(1 - N/theta_j) - f(alpha*C_E)*N,   f linear or Hill,   nine free θ as in Part 1
Only products such as alpha*beta (linear) or K_half/alpha (Hill) are identifiable, so they are fitted directly.
Compared with Part 1's dynamic model (same data, same SSE definition, start at t = 0).

Needs: results/pk-pd/parameters.csv (Part 1 best fit, for the reference curve)
Output: results/dna-damage/qss_test.json, figures/dna-damage/qss_vs_dynamic.png
Usage:  python 02_qss_test.py [--quick]
"""
import argparse
import os
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import core

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
panels = core.load_panels()


def logistic_const(t, N0, kp, k, theta):
    """Exact logistic solution with a constant extra death rate k."""
    r = kp - k
    e = np.exp(r * t)
    g = t if abs(r) < 1e-12 else np.expm1(r * t) / r
    return N0 * e / (1 + kp * N0 * g / theta)


def qss_curve(t, c, kp, kill, theta):
    t = np.asarray(t, float)
    N0 = c["y"][0]
    Nw = logistic_const(np.array([c["wash"]]), N0, kp, kill, theta)[0]
    pre = logistic_const(t, N0, kp, kill, theta)
    post = logistic_const(t - c["wash"], Nw, kp, 0.0, theta)
    return np.where(t < c["wash"], pre, post)


def kill_qss(dose, kind, q):
    if kind == "linear":
        return q[0] * dose                       # alpha*beta*C_E
    Kmax, Kp, n = q                              # Kp = K_half/alpha
    return Kmax / (1 + (Kp / dose) ** n)


def residuals(z, kind):
    nq = 1 if kind == "linear" else 3
    p = np.exp(z)
    kp, q, th = p[0], p[1:1 + nq], p[1 + nq:]
    res = []
    for c, theta in zip(panels, th):
        pred = qss_curve(c["t"], c, kp, kill_qss(c["dose"], kind, q), theta)
        res.append((pred - c["y"]) / c["y"].max())
    return np.concatenate(res)


rng = np.random.default_rng(1)
fits, out = {}, {}
for kind, guess in [("linear", [0.03, 1e-4]), ("hill", [0.03, 0.05, 100.0, 2.0])]:
    best = None
    for s in range(1 if args.quick else 12):
        g = np.log(np.r_[guess, np.full(9, 3e4)]) + (rng.normal(0, 0.8, len(guess) + 9) if s else 0)
        lo = np.log(np.r_[[1e-4], [1e-9] if kind == "linear" else [1e-6, 1e-3, 0.2], np.full(9, 100)])
        hi = np.log(np.r_[[0.12], [1.0] if kind == "linear" else [5.0, 1e7, 8.0], np.full(9, 1e8)])
        g = np.clip(g, lo + 1e-6, hi - 1e-6)
        r = least_squares(residuals, g, args=(kind,), bounds=(lo, hi), max_nfev=5 if args.quick else 4000)
        if best is None or r.cost < best.cost:
            best = r
    fits[kind] = best
    scored = np.concatenate([c["t"] > 0 for c in panels])   # t = 0 residuals are zero anyway
    rr_scored = residuals(best.x, kind)[scored]
    out[f"QSS-{kind}"] = dict(SSE=float(np.sum(rr_scored ** 2)), per_panel=core.per_panel_sse(panels, rr_scored),
                              params=list(map(float, np.exp(best.x))))
    print(f"QSS-{kind}: SSE={out[f'QSS-{kind}']['SSE']:.4f}")

# reference: Part 1 dynamic model with its published parameters
dp = core.load_part1_params()
p1 = dict(kp=dp.kp, Kmax=dp.Kmax, Khalf=dp.Khalf, n=dp.n, kBF=dp.kBF)
th1 = {p: dp[f"theta_{p}"] for p in core.PANELS}
pred1 = lambda c, tt, s: core.simulate("B0", p1, c, tt, s, theta=th1[c["panel"]], track_u=False)
r1 = core.scaled_residuals(panels, pred1, start=0)
out["Part1-dynamic"] = dict(SSE=float(np.sum(r1 ** 2)), per_panel=core.per_panel_sse(panels, r1))
out["timescales_h"] = dict(free_drug=1 / (core.KFE + core.KFB), bound_drug=1 / dp.kBF)
print(f"Part 1 dynamic model: SSE={out['Part1-dynamic']['SSE']:.4f}")
print(f"Timescales: free drug {out['timescales_h']['free_drug']:.2f} h, bound drug {out['timescales_h']['bound_drug']:.0f} h")
print("saved", core.save_json(out, "qss_test.json"))

# figure
os.makedirs(core.FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
ph = np.exp(fits["hill"].x)
for ax, c, th in zip(axes.flat, panels, ph[4:]):
    tt = np.linspace(0, c["t"][-1], 500)
    ax.axvspan(0, c["wash"], color="0.9", zorder=0)
    ax.plot(c["t"], c["y"], "ko", ms=3.5, label="Data", zorder=5)
    ax.plot(tt, pred1(c, tt, 0), color="C0", lw=2, label="Part 1: dynamic C_B(t) + Hill")
    ax.plot(tt, qss_curve(tt, c, ph[0], kill_qss(c["dose"], "hill", ph[1:4]), th), color="C3", lw=2, ls="--",
            label="QSS: f(α·C_E) + Hill")
    ax.set_title(f"({c['panel']}) {c['dose']:g} nM, {c['wash']:g} h", fontsize=10)
    ax.set_ylim(0, 4e4)
axes.flat[0].legend(fontsize=8, loc="upper left")
for ax in axes[-1]:
    ax.set_xlabel("Time since dosing (h)")
for ax in axes[:, 0]:
    ax.set_ylabel("Cell count")
fig.suptitle(f"QSS test: SSE {out['QSS-hill']['SSE']:.2f} (QSS + Hill) vs {out['Part1-dynamic']['SSE']:.2f} (Part 1)")
fig.tight_layout()
fig.savefig(os.path.join(core.FIG, "qss_vs_dynamic.png"), dpi=200)
