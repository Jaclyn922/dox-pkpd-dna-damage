"""Shared code for Part 2: paths, data loading, the PK-PD simulator and fit statistics.

Every other script in this folder imports from here, so the model equations are written once.

Model (all quantities per panel / treatment condition):
    C_E(t) = dose while the drug is on (0 <= t < wash), 0 after washout
    dC_F/dt = k_EF*(V_E/V_I)*C_E - (k_FE + k_FB)*C_F + k_BF*C_B      free intracellular drug
    dC_B/dt = k_FB*C_F - k_BF*C_B                                      bound drug
    dU/dt   = k_FB*C_F                                                 cumulative bound drug (never decreases)
    dN/dt   = k_p*N*(1 - N/theta) - f(C_B)*N - g(U)*N                  cell number
    f(C_B)  = K_max*C_B^n / (K_half^n + C_B^n)                         direct killing (Part 1)
    g(U)    depends on the damage model (see DAMAGE_PARAMS below)
"""
import os
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------- paths
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "observations.csv")
PART1_PARAMS = os.path.join(ROOT, "results", "pk-pd", "parameters.csv")
RES = os.path.join(ROOT, "results", "dna-damage")
FIG = os.path.join(ROOT, "figures", "dna-damage")

# ---------------------------------------------------------------- fixed constants (from Part 1 / McKenna et al. 2017)
K_EF, V_E, V_I = 3.5e-6, 250.0, 0.004629      # h^-1, uL, uL
IN = K_EF * V_E / V_I                          # effective uptake rate, h^-1
KFE, KFB = 1.25, 0.21                          # efflux and binding rates, h^-1
THETA_CONTROL = 3.81e4                         # untreated-control carrying capacity (paper, p. 7)
PANELS = "abcdefghi"

# ---------------------------------------------------------------- damage models
# Every model shares the five Part 1 parameters; damage models add their own.
BASE_PARAMS = ["kp", "Kmax", "Khalf", "n", "kBF"]
DAMAGE_PARAMS = {
    "B0": BASE_PARAMS,                                # no damage
    "U1": BASE_PARAMS + ["g"],                        # g(U) = g*U                          (linear)
    "U2": BASE_PARAMS + ["Gmax", "KU", "m"],          # g(U) = Gmax*U^m/(KU^m + U^m)        (threshold)
    "C1": BASE_PARAMS + ["phi", "KU", "m"],           # theta_eff = theta*(1 - phi*U^m/(KU^m + U^m))
    "S1": BASE_PARAMS + ["s", "w", "d"],              # arrested cells S that occupy space (see simulate)
}
MODEL_LABELS = {
    "B0": "No damage, one θ (B0)",
    "U1": "Linear irreversible damage (U1)",
    "S1": "Space-occupying arrested cells (S1)",
    "C1": "Damage-reduced carrying capacity (C1)",
    "U2": "Threshold irreversible damage (U2)",
}


# ---------------------------------------------------------------- data
def load_panels(path=DATA):
    """Return a list of nine dicts (a-i), each with dose, wash time, times, counts and max count."""
    data = pd.read_csv(path)
    panels = []
    for p, f in data.groupby("panel"):
        f = f.sort_values("time_h")
        panels.append(dict(panel=p, dose=f.dose_nM.iloc[0], wash=f.wash_h.iloc[0],
                           t=f.time_h.values, y=f.cells.values, scale=f.cells.max()))
    return panels


def load_part1_params(path=PART1_PARAMS, model="dynamic_hill"):
    """Part 1's best-fit parameters (MATLAB output, columns: model, parameter, estimate)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run Part 1 first and place its parameters.csv "
            "(reports/fig3_184/full/parameters.csv in the Part 1 code) in results/pk-pd/.")
    par = pd.read_csv(path)
    return par[par.model == model].set_index("parameter").estimate


def n_scored(panels):
    """Number of scored points: every observation after t = 0 (175 for the 184-point data set)."""
    return int(sum((c["t"] > 0).sum() for c in panels))


# ---------------------------------------------------------------- simulator
def hill(x, top, half, n):
    return top * x**n / (half**n + x**n) if x > 0 else 0.0


def simulate(model, p, c, t_out, start=1, theta=THETA_CONTROL, track_u=True):
    """Cell numbers at times t_out for one panel.

    model   : "B0", "U1", "U2", "C1" or "S1"
    p       : dict of parameter values (names as in DAMAGE_PARAMS)
    c       : one panel from load_panels()
    t_out   : output times, all >= c["t"][start]
    start   : index of the observation where the cell number is reset to the measured value.
              1 = first post-dose image (~24 h, as in the paper); 0 = t = 0.
              PK always runs from dosing (t = 0).
    theta   : carrying capacity used for this panel
    track_u : include the cumulative-binding state U (needed by every damage model;
              the nine-θ reference runs without it)
    """
    kp, Km, Kh, n, kbf = p["kp"], p["Kmax"], p["Khalf"], p["n"], p["kBF"]
    is_s1 = model == "S1"
    t0, N0 = c["t"][start], c["y"][start]

    def rhs(t, z):
        CE = c["dose"] if t < c["wash"] else 0.0
        CF, CB = z[0], z[1]
        dpk = [IN * CE - (KFE + KFB) * CF + kbf * CB, KFB * CF - kbf * CB]
        h = hill(CB, Km, Kh, n)
        if not track_u:
            N = np.exp(z[2])
            return dpk + [kp * (1 - N / theta) - h]
        U = z[2]
        dpk.append(KFB * CF)
        if is_s1:
            Pc, S = max(z[3], 0.0), max(z[4], 0.0)
            return dpk + [kp * Pc * (1 - (Pc + p["w"] * S) / theta) - h * Pc - p["s"] * h * Pc,
                          p["s"] * h * Pc - p["d"] * S]
        N = np.exp(z[3])
        if model == "C1":
            hu = U**p["m"] / (p["KU"]**p["m"] + U**p["m"]) if U > 0 else 0.0
            return dpk + [kp * (1 - N / (theta * (1 - p["phi"] * hu))) - h]
        extra = 0.0
        if model == "U1":
            extra = p["g"] * U
        elif model == "U2":
            extra = p["Gmax"] * U**p["m"] / (p["KU"]**p["m"] + U**p["m"]) if U > 0 else 0.0
        return dpk + [kp * (1 - N / theta) - h - extra]

    # initial state at dosing (the cell number before the reset point does not affect any output)
    if not track_u:
        z, idx = np.array([0.0, 0.0, np.log(N0)]), 2
    elif is_s1:
        z, idx = np.array([0.0, 0.0, 0.0, c["y"][0], 0.0]), 3
    else:
        z, idx = np.array([0.0, 0.0, 0.0, np.log(c["y"][0])]), 3

    t, res = 0.0, {t0: N0}
    for b in sorted(set([c["wash"], t0, t_out[-1]])):     # integrate piecewise: washout, reset, end
        if b <= t:
            continue
        want = t_out[(t_out > t) & (t_out <= b)] if t >= t0 else np.array([])
        sol = solve_ivp(rhs, [t, b], z, t_eval=np.unique(np.r_[want, b]), method="LSODA",
                        rtol=1e-8, atol=1e-10)
        for tt, col in zip(sol.t, sol.y.T):
            if tt in want:
                res[tt] = col[3] + col[4] if is_s1 else np.exp(col[idx])
        z = sol.y[:, -1].copy()
        t = b
        if abs(t - t0) < 1e-12:                          # reset cell number to the observation
            if is_s1:
                tot = z[3] + z[4]
                z[3] *= N0 / tot
                z[4] *= N0 / tot
            else:
                z[idx] = np.log(N0)
            res[t0] = N0
    return np.array([res[tt] for tt in t_out])


def pk_trajectory(c, kbf, t_out):
    """C_F, C_B and U at times t_out (PK only, from dosing)."""
    def rhs(t, z):
        CE = c["dose"] if t < c["wash"] else 0.0
        return [IN * CE - (KFE + KFB) * z[0] + kbf * z[1], KFB * z[0] - kbf * z[1], KFB * z[0]]
    a = solve_ivp(rhs, [0, c["wash"]], [0, 0, 0], dense_output=True, method="LSODA", rtol=1e-9)
    b = solve_ivp(rhs, [c["wash"], max(t_out[-1], c["wash"] + 1e-6)], a.y[:, -1], dense_output=True,
                  method="LSODA", rtol=1e-9)
    return np.array([a.sol(x) if x <= c["wash"] else b.sol(x) for x in t_out]).T


# ---------------------------------------------------------------- fit statistics
def scaled_residuals(panels, predict, start=1):
    """Residuals (predicted - observed) / max(observed in that panel) at every t > 0 point.

    predict(c, t_out, start) must return predicted cell numbers at t_out.
    """
    out = []
    for c in panels:
        tt = c["t"][start:]
        full = np.full(len(c["t"]), np.nan)
        full[start:] = predict(c, tt, start)
        m = c["t"] > 0
        out.append((full[m] - c["y"][m]) / c["scale"])
    return np.concatenate(out)


def per_panel_sse(panels, resid):
    out, k = {}, 0
    for c in panels:
        n = int((c["t"] > 0).sum())
        out[c["panel"]] = float(np.sum(resid[k:k + n] ** 2))
        k += n
    return out


def aicc(sse, q, m):
    """Pseudo-AICc from SSE (assumes independent, equal-variance errors)."""
    return m * np.log(sse / m) + 2 * q + 2 * q * (q + 1) / (m - q - 1)


def save_json(obj, name):
    import json
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    return path


def load_json(name):
    import json
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run the earlier scripts first (see run_all.sh).")
    with open(path) as f:
        return json.load(f)
