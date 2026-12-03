"""Step 3: show that "drug slowly unbinds" and "DNA damage is slowly repaired" give the same fit.

Part 1:  dC_B/dt = k_FB*C_F - k_BF*C_B          killing = Hill(C_B)        (reversible binding)
Damage:  dD/dt   = k_FB*C_F - k_rep*D           killing = Hill(D)          (binding irreversible, k_BF = 0)

k_rep is set to the decay rate of C_B in Part 1's model (the slow eigenvalue of the PK system).
Nothing else is refitted. If both SSEs match, cell counts alone cannot tell the two mechanisms apart,
so a damage memory driven by C_B adds nothing new.

Needs: results/pk-pd/parameters.csv (Part 1 best fit)
Output: results/dna-damage/equivalence.json
"""
import numpy as np
from scipy.integrate import solve_ivp
import core

panels = core.load_panels()
dp = core.load_part1_params()
kbf = dp.kBF
KFE, KFB, IN = core.KFE, core.KFB, core.IN
fast = (KFE + KFB + kbf + np.sqrt((KFE + KFB - kbf) ** 2 + 4 * KFB * kbf)) / 2
slow = KFE * kbf / fast                                  # effective decay rate of C_B after washout


def panel_sse(c, mode, krep):
    def rhs(t, z):
        CF, S, lN = z
        CE = c["dose"] if t < c["wash"] else 0
        if mode == "drug":        # Part 1: S = C_B, reversible unbinding
            dCF = IN * CE - (KFE + KFB) * CF + kbf * S
            dS = KFB * CF - kbf * S
        else:                     # damage: k_BF = 0, S = damage D made by binding, repaired at k_rep
            dCF = IN * CE - (KFE + KFB) * CF
            dS = KFB * CF - krep * S
        k = core.hill(S, dp.Kmax, dp.Khalf, dp.n)
        return [dCF, dS, dp.kp * (1 - np.exp(lN) / dp[f"theta_{c['panel']}"]) - k]
    t = c["t"]
    a = solve_ivp(rhs, [0, c["wash"]], [0, 0, np.log(c["y"][0])], rtol=1e-9, atol=1e-11, method="LSODA")
    b = solve_ivp(rhs, [c["wash"], t[-1]], a.y[:, -1], t_eval=t[t > c["wash"]], rtol=1e-9, atol=1e-11,
                  method="LSODA")
    a2 = solve_ivp(rhs, [0, c["wash"]], [0, 0, np.log(c["y"][0])], t_eval=t[t <= c["wash"]], rtol=1e-9,
                   atol=1e-11, method="LSODA")
    N = np.exp(np.r_[a2.y[2], b.y[2]])
    return float(np.sum(((N - c["y"]) / c["y"].max()) ** 2))


sse_drug = sum(panel_sse(c, "drug", 0) for c in panels)
sse_damage = sum(panel_sse(c, "damage", slow) for c in panels)
print(f"Drug unbinding (Part 1, k_BF = {kbf:.5f} 1/h):        SSE = {sse_drug:.6f}")
print(f"Damage repair  (k_BF = 0, k_rep = {slow:.5f} 1/h): SSE = {sse_damage:.6f}")
print("saved", core.save_json(dict(SSE_drug_unbinding=sse_drug, SSE_damage_repair=sse_damage,
                                   kBF=float(kbf), k_rep=float(slow)), "equivalence.json"))
